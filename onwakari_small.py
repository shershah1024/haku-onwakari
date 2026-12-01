"""Haku Onwakari Small — Standalone PyTorch loader and CLI (EmbeddingGemma 2 audio tower + 8-layer IPA CTC head)."""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4AudioModel

LAYERS = (5, 6, 7, 8)
L79 = (7, 8, 9)


class Block(nn.Module):
    def __init__(self, d: int, h: int, ff: int):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.dr = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor], pad: torch.Tensor) -> torch.Tensor:
        y = self.n1(x)
        x = x + self.dr(self.att(y, y, y, attn_mask=mask, key_padding_mask=pad, need_weights=False)[0])
        return x + self.dr(self.ff(self.n2(x)))


class EG2IPAHeadCLU(nn.Module):
    """8-layer Transformer IPA CTC head (~59.5M params, 2x upsampling to 50 fps)."""

    def __init__(self, vocab_size: int = 552):
        super().__init__()
        self.up = 2
        self.arch = "CL"
        self.w = nn.Parameter(torch.zeros(len(LAYERS)))
        d, nl, h, ff = 768, 8, 12, 3072
        self.inp = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d))
        self.inp11 = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d))
        self.w79 = nn.Parameter(torch.zeros(len(L79)))
        self.inp79 = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, d))
        self.blocks = nn.ModuleList([Block(d, h, ff) for _ in range(nl)])
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, vocab_size)

    def forward(self, L: Dict[int, torch.Tensor], n: torch.Tensor) -> torch.Tensor:
        x = sum(wi * L[k] for wi, k in zip(torch.softmax(self.w, 0), LAYERS))
        x = self.inp(x.float())
        x = x + self.inp11(L[11].float())
        x = x + self.inp79(sum(wi * L[k] for wi, k in zip(torch.softmax(self.w79, 0), L79)).float())
        x = F.interpolate(x.transpose(1, 2), scale_factor=self.up, mode="linear", align_corners=False).transpose(1, 2)
        T = x.shape[1]
        pad = torch.arange(T, device=x.device)[None] >= (n * self.up)[:, None]
        for b in self.blocks:
            x = b(x, None, pad)
        return self.out(self.norm(x))


class SlimEG2Student(nn.Module):
    """Self-contained EmbeddingGemma 2 audio trunk (layers 0-11 only) + 8-layer IPA CTC head."""

    def __init__(self, slim_cfg: dict, vocab_size: int = 552):
        super().__init__()
        self.slim_cfg = slim_cfg
        acfg = Gemma4AudioConfig.from_dict(slim_cfg["audio_config"])
        self.audio_tower = Gemma4AudioModel(acfg)
        # Strip unused output_proj (the head taps intermediate audio layers directly)
        if hasattr(self.audio_tower, "output_proj"):
            self.audio_tower.output_proj = nn.Identity()
        mel_cfg = slim_cfg["mel_config"]
        self.frame_length = int(mel_cfg["frame_length"])
        self.hop_length = int(mel_cfg["hop_length"])
        self.fft_length = int(mel_cfg["fft_length"])
        self.register_buffer("mel_window", torch.zeros(self.frame_length, dtype=torch.float32))
        self.register_buffer("mel_filters", torch.zeros(self.fft_length // 2 + 1, int(mel_cfg["n_mels"]), dtype=torch.float32))
        self.head = EG2IPAHeadCLU(vocab_size=vocab_size)

    def mel(self, w: torch.Tensor, am: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        pl = self.frame_length // 2
        w = F.pad(w, (pl, 0))
        am = F.pad(am, (pl, 0))
        fr = w.unfold(-1, self.frame_length + 1, self.hop_length)[..., :-1] * self.mel_window
        lm = torch.log(torch.fft.rfft(fr, n=self.fft_length).abs() @ self.mel_filters + 1e-3)
        ends = torch.arange(lm.shape[1], device=w.device) * self.hop_length + self.frame_length
        m = am[:, ends].bool()
        return lm * m[..., None], m

    @torch.no_grad()
    def forward_audio_layers(self, wavs: List[np.ndarray], audio_dtype: torch.dtype = torch.float32):
        dev = self.mel_window.device
        B = len(wavs)
        n_ = -(-max(len(x) for x in wavs) // 128) * 128
        w = np.zeros((B, n_), np.float32)
        am = np.zeros_like(w)
        for j, x in enumerate(wavs):
            xf = np.asarray(x, dtype=np.float32)
            w[j, : len(xf)] = xf
            am[j, : len(xf)] = 1.0
        wt = torch.from_numpy(w).to(dev)
        amt = torch.from_numpy(am).to(dev)
        f, m = self.mel(wt, amt)
        # Run Gemma4AudioModel directly (exact same internal mask & conformer path as get_audio_features,
        # skipping output_proj + embed_audio!)
        cap = {}
        hooks = []
        for i, lyr in enumerate(self.audio_tower.layers):
            def _mk(k):
                def _h(_m, _inp, out):
                    cap[k] = out[0] if isinstance(out, tuple) else (out.last_hidden_state if hasattr(out, "last_hidden_state") else out)
                return _h
            hooks.append(lyr.register_forward_hook(_mk(i)))
        try:
            _ = self.audio_tower(f.to(audio_dtype), m)
        finally:
            for h in hooks:
                h.remove()
        L = {k: (h.reshape(B, -1, h.shape[-1]) if h.dim() == 2 else h) for k, h in cap.items()}
        T = L[11].shape[1]
        n_frames = ((m.sum(1) + 3) // 4).clamp(max=T)
        return L, n_frames

    @torch.no_grad()
    def forward_waveforms(self, wavs: List[np.ndarray], use_bf16_head: bool = True):
        audio_dtype = next(self.audio_tower.parameters()).dtype
        L, n_frames = self.forward_audio_layers(wavs, audio_dtype=audio_dtype)
        if use_bf16_head and next(self.head.parameters()).is_cuda:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.head(L, n_frames)
        else:
            logits = self.head(L, n_frames)
        return logits, (n_frames * self.head.up).to(torch.long)


def load_slim_student(
    trunk_path: Union[str, Path],
    head_path: Union[str, Path],
    config_path: Union[str, Path],
    vocab_path: Union[str, Path],
    device: str = "cuda",
    trunk_dtype: torch.dtype = torch.float32,
):
    cfg = json.load(open(config_path, encoding="utf-8"))
    vocab_obj = json.load(open(vocab_path, encoding="utf-8"))
    vocab = vocab_obj["vocab"] if isinstance(vocab_obj, dict) else vocab_obj
    model = SlimEG2Student(cfg, vocab_size=len(vocab))
    trunk_sd = st_load(str(trunk_path), device="cpu")
    model.mel_window.copy_(trunk_sd.pop("mel_window").float())
    model.mel_filters.copy_(trunk_sd.pop("mel_filters").float())
    model.audio_tower.load_state_dict(trunk_sd, strict=True)
    h_ckpt = torch.load(head_path, map_location="cpu", weights_only=False)
    h_sd = h_ckpt["ema_head"] if isinstance(h_ckpt, dict) and "ema_head" in h_ckpt else h_ckpt
    model.head.load_state_dict({k: v.float() for k, v in h_sd.items()}, strict=True)
    model.audio_tower.to(device=device, dtype=trunk_dtype).eval()
    model.mel_window = model.mel_window.to(device=device, dtype=torch.float32)
    model.mel_filters = model.mel_filters.to(device=device, dtype=torch.float32)
    model.head.to(device=device, dtype=torch.float32).eval()
    return model, vocab, cfg


def decode_ctc_greedy(logits: torch.Tensor, flens: torch.Tensor, vocab: List[str]) -> List[str]:
    ids = logits.argmax(dim=-1).cpu().tolist()
    fl = flens.cpu().tolist()
    out = []
    for i in range(len(ids)):
        prev = -1
        toks = []
        for t in range(int(fl[i])):
            c = int(ids[i][t])
            if c != prev and c != 0:
                toks.append(vocab[c])
            prev = c
        while toks and toks[0] == "|":
            toks.pop(0)
        while toks and toks[-1] == "|":
            toks.pop()
        out.append(" ".join(toks))
    return out

if __name__ == "__main__":
    import argparse
    import soundfile as sf
    from huggingface_hub import hf_hub_download

    ap = argparse.ArgumentParser(description="Transcribe 16 kHz audio to IPA with Haku Onwakari Small.")
    ap.add_argument("wav", help="Path to 16 kHz mono WAV/FLAC file")
    ap.add_argument("--trunk", default="", help="Local path to slim_eg2_audio_trunk.safetensors")
    ap.add_argument("--head", default="", help="Local path to polished_head.pt")
    ap.add_argument("--repo", default="ShahirHF/haku-onwakari-small")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    cfg_p = here / "small" / "slim_config.json"
    voc_p = here / "small" / "vocab.json"
    trunk_p = args.trunk or hf_hub_download(args.repo, "slim_eg2_audio_trunk.safetensors")
    head_p = args.head or hf_hub_download(args.repo, "polished_head.pt")
    tdt = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model, vocab, _ = load_slim_student(
        trunk_p, head_p,
        cfg_p if cfg_p.exists() else hf_hub_download(args.repo, "slim_config.json"),
        voc_p if voc_p.exists() else hf_hub_download(args.repo, "vocab.json"),
        device=args.device, trunk_dtype=tdt,
    )
    wav, sr = sf.read(args.wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 16000, f"Expected 16 kHz audio, got {sr} Hz"
    logits, flens = model.forward_waveforms([wav])
    print(decode_ctc_greedy(logits, flens, vocab)[0])
