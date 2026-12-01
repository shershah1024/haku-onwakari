"""Haku Onwakari Large — Standalone quantized PyTorch loader and CLI.

Supports:
  - bnb_nf4_int8h  (750 MB NF4 4-bit trunk + INT8 head; CUDA + bitsandbytes)
  - int8_all       (1.34 GB lossless pure-PyTorch INT8; CPU & GPU, zero bitsandbytes)
"""
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from transformers import Wav2Vec2Config, Wav2Vec2Model

try:
    import bitsandbytes as bnb
    HAS_BNB = True
except Exception:
    HAS_BNB = False


class SwiGLU(nn.Module):
    def __init__(self, d: int, ffn: int, drop: float = 0.1):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * ffn)
        self.w3 = nn.Linear(ffn, d)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class ConformerBlock(nn.Module):
    def __init__(self, d: int = 640, n_heads: int = 10, ffn: int = 1792, conv_k: int = 15, drop: float = 0.1):
        super().__init__()
        self.ff1_ln = nn.LayerNorm(d)
        self.ff1 = SwiGLU(d, ffn, drop)
        self.attn_ln = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, dropout=drop, batch_first=True)
        self.attn_drop = nn.Dropout(drop)
        self.conv_ln = nn.LayerNorm(d)
        self.pw1 = nn.Conv1d(d, 2 * d, 1)
        self.dw = nn.Conv1d(d, d, conv_k, padding=conv_k // 2, groups=d)
        self.gn = nn.GroupNorm(32, d)
        self.pw2 = nn.Conv1d(d, d, 1)
        self.conv_drop = nn.Dropout(drop)
        self.ff2_ln = nn.LayerNorm(d)
        self.ff2 = SwiGLU(d, ffn, drop)
        self.final_ln = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + 0.5 * self.ff1(self.ff1_ln(x))
        h = self.attn_ln(x)
        h, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + self.attn_drop(h)
        c = self.conv_ln(x).transpose(1, 2)
        c = F.glu(self.pw1(c), dim=1)
        c = self.dw(c)
        if key_padding_mask is not None:
            c = c.masked_fill(key_padding_mask.unsqueeze(1), 0.0)
        c = F.silu(self.gn(c))
        c = self.conv_drop(self.pw2(c)).transpose(1, 2)
        x = x + c
        x = x + 0.5 * self.ff2(self.ff2_ln(x))
        return self.final_ln(x)


class ConformerIPAHead8L(nn.Module):
    def __init__(self, vocab_size=552, d_in=2048, d=640, n_layers=8, n_heads=10, ffn=1792, conv_k=15, drop=0.1, n_taps=6):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_taps))
        self.in_ln = nn.LayerNorm(d_in)
        self.in_proj = nn.Linear(d_in, d)
        self.in_drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([ConformerBlock(d, n_heads, ffn, conv_k, drop) for _ in range(n_layers)])
        self.mid_idx = n_layers // 2 - 1
        self.mid_head = nn.Linear(d, vocab_size)
        self.mid_back = nn.Linear(vocab_size, d)
        self.out_head = nn.Linear(d, vocab_size)
        self.feat_head = nn.Linear(d, 24)

    def forward(self, feats: torch.Tensor, lengths: torch.Tensor):
        w = torch.softmax(self.layer_w, dim=0).view(1, 1, -1, 1)
        x = (feats * w).sum(dim=2)
        x = self.in_drop(F.silu(self.in_proj(self.in_ln(x))))
        T = x.shape[1]
        kpm = torch.arange(T, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1)
        mid_logits = None
        for i, blk in enumerate(self.blocks):
            x = blk(x, key_padding_mask=kpm)
            if i == self.mid_idx:
                mid_logits = self.mid_head(x)
                x = x + self.mid_back(torch.softmax(mid_logits.float(), dim=-1).to(x.dtype))
        return self.out_head(x), mid_logits, self.feat_head(x)


class WeightOnlyInt8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("qweight", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.empty((out_features, 1), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float16))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        w = self.qweight.to(dt) * self.scale.to(dt)
        b = self.bias.to(dt) if self.bias is not None else None
        return F.linear(x, w, b)


class WeightOnlyInt4Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, group_size: int = 64, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.pad_in = (group_size - (in_features % group_size)) % group_size
        eff_in = in_features + self.pad_in
        self.n_groups = eff_in // group_size
        self.register_buffer("qweight", torch.empty((out_features, eff_in // 2), dtype=torch.uint8))
        self.register_buffer("scales", torch.empty((out_features, self.n_groups), dtype=torch.float16))
        self.register_buffer("zeros", torch.empty((out_features, self.n_groups), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=torch.float16))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        lo = (self.qweight & 0x0F).to(dt)
        hi = ((self.qweight >> 4) & 0x0F).to(dt)
        q = torch.stack((lo, hi), dim=-1).view(self.out_features, self.n_groups, self.group_size)
        w = (q * self.scales.to(dt).unsqueeze(-1) + self.zeros.to(dt).unsqueeze(-1)).view(self.out_features, -1)
        if self.pad_in:
            w = w[:, : self.in_features]
        b = self.bias.to(dt) if self.bias is not None else None
        return F.linear(x, w, b)


class WeightOnlyInt8Conv1d(nn.Module):
    def __init__(self, in_c: int, out_c: int, kernel_size, stride, padding, dilation, groups, bias: bool = True):
        super().__init__()
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        k = kernel_size[0] if isinstance(kernel_size, tuple) else kernel_size
        self.register_buffer("qweight", torch.empty((out_c, in_c // groups, k), dtype=torch.int8))
        self.register_buffer("scale", torch.empty((out_c, 1, 1), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.empty((out_c,), dtype=torch.float16))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        w = self.qweight.to(dt) * self.scale.to(dt)
        b = self.bias.to(dt) if self.bias is not None else None
        return F.conv1d(x, w, b, self.stride, self.padding, self.dilation, self.groups)


class QuantizedMultiheadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, mode: str = "int8", group_size: int = 64):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        if mode == "int8":
            self.in_proj = WeightOnlyInt8Linear(embed_dim, 3 * embed_dim, bias=True)
            self.out_proj = WeightOnlyInt8Linear(embed_dim, embed_dim, bias=True)
        else:
            self.in_proj = WeightOnlyInt4Linear(embed_dim, 3 * embed_dim, group_size=group_size, bias=True)
            self.out_proj = WeightOnlyInt4Linear(embed_dim, embed_dim, group_size=group_size, bias=True)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=False):
        B, T, D = query.shape
        qkv = self.in_proj(query).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn_mask = None
        if key_padding_mask is not None:
            attn_mask = torch.zeros((B, 1, 1, T), dtype=q.dtype, device=q.device)
            attn_mask = attn_mask.masked_fill(key_padding_mask[:, None, None, :], torch.finfo(q.dtype).min)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D)), None


class SlimOmni3BTeacher(nn.Module):
    def __init__(self, slim_cfg: dict):
        super().__init__()
        self.slim_cfg = slim_cfg
        self.tap_layers = tuple(slim_cfg["tap_layers_0based"])
        self.tap_set = frozenset(self.tap_layers)
        w2v = Wav2Vec2Model(Wav2Vec2Config.from_dict(slim_cfg["backbone_config"]))
        self.feature_extractor = w2v.feature_extractor
        self.feature_projection = w2v.feature_projection
        self.encoder = w2v.encoder
        self._len_fn = w2v._get_feat_extract_output_lengths
        hc = slim_cfg["head_config"]
        self.head = ConformerIPAHead8L(
            vocab_size=hc["vocab_size"], d_in=hc["d_in"], d=hc["d_model"],
            n_layers=hc["n_layers"], n_heads=hc["n_heads"], ffn=hc["ffn_dim"],
            conv_k=hc["conv_kernel_size"], drop=hc["dropout"], n_taps=len(self.tap_layers),
        )

    @torch.no_grad()
    def forward_padded(self, xt: torch.Tensor, amt: torch.Tensor, wav_lens_t: torch.Tensor):
        flens = self._len_fn(wav_lens_t).clamp(min=1)
        extract_features = self.feature_extractor(xt).transpose(1, 2)
        hidden_states, _ = self.feature_projection(extract_features)
        B, T, _ = hidden_states.shape
        enc_mask = torch.arange(T, device=hidden_states.device).unsqueeze(0) < flens.unsqueeze(1)
        hidden_states = hidden_states.masked_fill(~enc_mask.unsqueeze(-1), 0.0)
        hidden_states = hidden_states + self.encoder.pos_conv_embed(hidden_states)
        if hasattr(self.encoder, "layer_norm") and self.encoder.layer_norm is not None:
            if not getattr(self.encoder.config, "do_stable_layer_norm", False):
                hidden_states = self.encoder.layer_norm(hidden_states)
        attn_mask = torch.zeros((B, 1, 1, T), dtype=hidden_states.dtype, device=hidden_states.device)
        attn_mask = attn_mask.masked_fill(~enc_mask[:, None, None, :], torch.finfo(hidden_states.dtype).min)
        taps = []
        for i, layer in enumerate(self.encoder.layers):
            out = layer(hidden_states, attention_mask=attn_mask)
            hidden_states = out[0] if isinstance(out, tuple) else out
            if i in self.tap_set:
                taps.append(hidden_states)
        feats = torch.stack(taps, dim=2)
        flens = flens.clamp(max=feats.shape[1])
        logits, _, _ = self.head(feats, flens)
        return logits, flens

    @torch.no_grad()
    def forward_waveforms(self, wavs: List[np.ndarray]):
        dev = next(self.parameters()).device
        dt = next(self.parameters()).dtype
        B = len(wavs)
        lens = [len(w) for w in wavs]
        max_l = max(lens)
        x = np.zeros((B, max_l), dtype=np.float32)
        am = np.zeros((B, max_l), dtype=np.int64)
        for i, w in enumerate(wavs):
            wf = np.asarray(w, dtype=np.float32)
            wf = wf - float(wf.mean())
            sd = float(np.sqrt(np.mean(wf ** 2)))
            if sd > 1e-6:
                wf = wf / sd
            x[i, : len(wf)] = wf
            am[i, : len(wf)] = 1
        xt = torch.from_numpy(x).to(dev, dtype=dt)
        amt = torch.from_numpy(am).to(dev)
        wlt = torch.tensor(lens, dtype=torch.long, device=dev)
        return self.forward_padded(xt, amt, wlt)


def _prepare_quant_skeleton(root: nn.Module, mode: str, compute_dtype, group_size=64, skip_names=(), conv_min=0, prefix=""):
    for name, child in list(root.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if any(s in full for s in skip_names):
            continue
        if isinstance(child, nn.MultiheadAttention):
            setattr(root, name, QuantizedMultiheadAttention(child.embed_dim, child.num_heads, mode=mode, group_size=group_size))
        elif isinstance(child, nn.Linear):
            if mode == "int8":
                setattr(root, name, WeightOnlyInt8Linear(child.in_features, child.out_features, bias=(child.bias is not None)))
            elif mode == "int4_wo":
                setattr(root, name, WeightOnlyInt4Linear(child.in_features, child.out_features, group_size=group_size, bias=(child.bias is not None)))
            elif mode == "bnb_nf4":
                assert HAS_BNB, "Install bitsandbytes to load bnb_nf4_int8h"
                setattr(root, name, bnb.nn.Linear4bit(
                    child.in_features, child.out_features, bias=(child.bias is not None),
                    compute_dtype=compute_dtype, compress_statistics=True, quant_type="nf4",
                ))
            else:
                raise ValueError(mode)
        elif conv_min > 0 and isinstance(child, nn.Conv1d) and child.weight.numel() >= conv_min:
            setattr(root, name, WeightOnlyInt8Conv1d(
                child.in_channels, child.out_channels, child.kernel_size,
                child.stride, child.padding, child.dilation, child.groups,
                bias=(child.bias is not None),
            ))
        else:
            _prepare_quant_skeleton(child, mode, compute_dtype, group_size, skip_names, conv_min, full)


def load_quantized_slim_teacher(
    weights_path: Union[str, Path],
    config_path: Union[str, Path],
    vocab_path: Union[str, Path],
    variant: str = "bnb_nf4_int8h",
    head_weights_path: Optional[Union[str, Path]] = None,
    device: str = "cuda",
    compute_dtype: torch.dtype = torch.float16,
):
    """Load a pre-quantized SlimOmni3BTeacher directly from safetensors."""
    cfg = json.load(open(config_path, encoding="utf-8"))
    vocab_obj = json.load(open(vocab_path, encoding="utf-8"))
    vocab = vocab_obj["vocab"] if isinstance(vocab_obj, dict) else vocab_obj

    SPECS = {
        "int8_all": ("int8", "int8", 64),
        "bnb_nf4_int8h": ("bnb_nf4", "int8", 64),
        "wo_int4_g64_int8h": ("int4_wo", "int8", 64),
    }
    assert variant in SPECS, f"Unknown variant {variant}; expected one of {list(SPECS)}"
    trunk_mode, head_mode, gs = SPECS[variant]

    model = SlimOmni3BTeacher(cfg).to(dtype=compute_dtype)
    _prepare_quant_skeleton(model.encoder.layers, trunk_mode, compute_dtype, group_size=gs, prefix="encoder.layers")
    _prepare_quant_skeleton(model.encoder.pos_conv_embed, "int8", compute_dtype, conv_min=100_000, prefix="encoder.pos_conv_embed")
    _prepare_quant_skeleton(model.head, head_mode, compute_dtype, group_size=gs, skip_names=("feat_head",), conv_min=100_000, prefix="head")

    sd = st_load(str(weights_path), device="cpu")
    if head_weights_path is not None:
        hsd = st_load(str(head_weights_path), device="cpu")
        for k, v in hsd.items():
            full_k = k if k.startswith("head.") else f"head.{k}"
            sd[full_k] = v

    if trunk_mode == "bnb_nf4":
        # Load pre-quantized bnb Linear4bit modules via Params4bit.from_prequantized
        consumed = set()
        for mod_name, mod in model.named_modules():
            if isinstance(mod, bnb.nn.Linear4bit):
                w_key = f"{mod_name}.weight"
                b_key = f"{mod_name}.bias"
                qstats = {k[len(w_key) + 1 :]: v for k, v in sd.items() if k.startswith(w_key + ".")}
                consumed.add(w_key)
                consumed.update(f"{w_key}.{sk}" for sk in qstats)
                mod.weight = bnb.nn.Params4bit.from_prequantized(
                    data=sd[w_key], quantized_stats=qstats, requires_grad=False, device=device,
                )
                if b_key in sd:
                    mod.bias = nn.Parameter(sd[b_key].to(device=device, dtype=compute_dtype), requires_grad=False)
                    consumed.add(b_key)
        rem = {k: v for k, v in sd.items() if k not in consumed}
        missing, unexpected = model.load_state_dict(rem, strict=False)
        # Only bnb Linear4bit weights/biases should appear in missing (already loaded above!)
        bad_missing = [k for k in missing if not any(k.startswith(f"encoder.layers.") and (k.endswith(".weight") or k.endswith(".bias")) for _ in [0])]
        assert not unexpected, f"Unexpected keys: {unexpected[:5]}"
        assert not bad_missing, f"Missing keys: {bad_missing[:5]}"
    else:
        model.load_state_dict(sd, strict=True)

    model = model.to(device).eval()
    for p in model.parameters():
        if p.dtype in (torch.float32, torch.bfloat16, torch.float16) and p.dtype != compute_dtype:
            p.data = p.data.to(compute_dtype)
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

    ap = argparse.ArgumentParser(description="Transcribe 16 kHz audio to IPA with Haku Onwakari Large.")
    ap.add_argument("wav", help="Path to 16 kHz mono WAV/FLAC file")
    ap.add_argument("--variant", default="int8_all", choices=["int8_all", "bnb_nf4_int8h"])
    ap.add_argument("--weights", default="", help="Local path to quantized .safetensors (defaults to HF download)")
    ap.add_argument("--repo", default="ShahirHF/haku-onwakari-large")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    w_file = {
        "int8_all": "slim_teacher_int8_all.safetensors",
        "bnb_nf4_int8h": "slim_teacher_bnb_nf4_int8h.safetensors",
    }[args.variant]
    here = Path(__file__).resolve().parent
    cfg_p = here / "large" / "slim_config.json"
    voc_p = here / "large" / "vocab.json"
    w_p = args.weights or hf_hub_download(args.repo, w_file)
    dt = torch.float16 if args.device.startswith("cuda") else torch.float32
    model, vocab, _ = load_quantized_slim_teacher(
        w_p,
        cfg_p if cfg_p.exists() else hf_hub_download(args.repo, "slim_config.json"),
        voc_p if voc_p.exists() else hf_hub_download(args.repo, "vocab.json"),
        variant=args.variant, device=args.device, compute_dtype=dt,
    )
    wav, sr = sf.read(args.wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 16000, f"Expected 16 kHz audio, got {sr} Hz"
    logits, flens = model.forward_waveforms([wav])
    print(decode_ctc_greedy(logits, flens, vocab)[0])
