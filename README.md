# Haku Onwakari

Multilingual speech-to-IPA (International Phonetic Alphabet) phone recognition in two standalone models:

- **Haku Onwakari Large** — **750 MB** (`NF4`, GPU, `85×` real-time on T4) or **1.34 GB** (`INT8`, CPU & GPU, zero extra dependencies), under **Apache-2.0**.
- **Haku Onwakari Small** — **362.8M** parameters on EmbeddingGemma 2's audio encoder (`725.75 MB` unquantized PyTorch; `RTF 0.45` on 2 CPU threads; `93.1×` RT `mel→phones` on M1 Core ML), under **CC-BY-SA-4.0**.

**Quick links:**
- **Hugging Face weights:** [ShahirHF/haku-onwakari-large](https://huggingface.co/ShahirHF/haku-onwakari-large) (`Apache-2.0`) · [ShahirHF/haku-onwakari-small](https://huggingface.co/ShahirHF/haku-onwakari-small) (`CC-BY-SA-4.0`)
- **Core ML packages (Apple Silicon):** [GitHub Release v1.0](https://github.com/shershah1024/haku-onwakari/releases/tag/v1.0)
- **Per-language results:** [haku.sh/models/onwakari/languages](https://haku.sh/models/onwakari/languages) · [LANGUAGES.md](./LANGUAGES.md)
- **Launch announcement:** [X post](https://x.com/TslShahir/status/2128148122320961761) · [@TslShahir](https://x.com/TslShahir)

### Benchmark overview (PanPhon PFER %, lower is better)

`POWSM-CTC` is evaluated with explicit per-language prompts (`<eng>`, `<hin>`, `<lang>`) and long-form decoding; `Haku Onwakari` is language-agnostic (no language prompt required).

| Model | Licence | Commercial | VoxAngeles *(95 langs, n=5,420)* | Unseen families *(13 langs, n=789)* | Vaani Hindi *(n=50)* | Lahaja Hindi *(n=50)* | Svarah Ind-EN *(n=400)* | L2-ARCTIC *(n=3,000)* | L2A Error F1 |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|
| **Haku Onwakari Large (NF4)** | **Apache-2.0** | **Yes** | 13.81 | **18.40** | **6.80** | **5.02** | **6.02** | 7.42 | 0.2747 |
| **Haku Onwakari Small** | **CC-BY-SA-4.0** | **Yes (SA)** | **13.80** | 20.02 | **6.82** | **4.98** | 8.64 | 7.66 | 0.3155 |
| `POWSM-CTC` *(lang-prompted)* | `CC-BY-4.0` | Yes | 15.60 `<unk>` | 21.51 | 14.40 `<hin>` | 11.96 `<hin>` | 9.48 `<eng>` | 7.31 `<eng>` | 0.3025 |
| `ZIPA-Large-CCBY` | `CC-BY-4.0` | Yes | 17.13 | 20.90 | 14.34 | 10.24 | 8.35 | **6.59** | 0.2862 |
| `W2V2P-XLSR53` | `Apache-2.0` | Yes | 13.84 | 19.21 | 16.99 | 12.74 | 12.78 | 8.16 | **0.3736** |
| `PhoneticXeus` *(ref)* | `CC-BY-NC-SA-4.0` | No | **13.59** | 19.32 | 15.00 | 11.22 | 9.15 | 6.83 | 0.2488 |

*Checkpoint selection note: Onwakari Large's released checkpoint was chosen using Svarah and VoxAngeles scores, so its numbers on those two sets are optimistic; the unselected final checkpoint scored `6.46–6.69%` on Svarah and `14.64%` on VoxAngeles.*

*Where rivals are ahead: `ZIPA-Large-CCBY` (`6.59%`) and `POWSM-CTC <eng>` (`7.31%`) lead on L2-ARCTIC PFER; `W2V2P-XLSR53` (`0.3736`) leads L2-ARCTIC error F1; language-prompted `POWSM-CTC` leads on Spanish, Swahili, Turkish, and Japanese; Mandarin (`cmn`) is not supported.*

---

## The name

**音分かり (onwakari)**: understanding sounds. The models convert speech across languages into IPA phone sequences. They pair with [**Haku Kikiwake**](https://github.com/shershah1024/haku-kikiwake) (**聞き分け**, telling 52 languages apart by ear).

---

## Models & files

This repository contains the loader code, configs, model cards, and evaluation tables. Model weights live on Hugging Face (two repositories matching their two licences):

1. **Haku Onwakari Large** (`Apache-2.0`) — [MODEL_CARD_LARGE.md](./MODEL_CARD_LARGE.md) · Hugging Face: [`ShahirHF/haku-onwakari-large`](https://huggingface.co/ShahirHF/haku-onwakari-large)
   - Architecture: 24-layer pruned `facebook/omniASR-W2V-3B` backbone (`1.25B` params) + 8-layer Conformer CTC head (`80.63M` params, 552-token IPA vocab, 50 fps).
   - `slim_teacher_bnb_nf4_int8h.safetensors` (`749.98 MB`) — NF4 4-bit trunk + INT8 head (`1.47 GB` peak VRAM, `85×` real-time on T4; requires CUDA + `bitsandbytes`).
   - `slim_teacher_int8_all.safetensors` (`1,335.42 MB`) — pure-PyTorch INT8 (`2.03 GB` VRAM, `77×` real-time on T4; runs on CPU or GPU with no `bitsandbytes`).
2. **Haku Onwakari Small** (`CC-BY-SA-4.0`) — [MODEL_CARD_SMALL.md](./MODEL_CARD_SMALL.md) · Hugging Face: [`ShahirHF/haku-onwakari-small`](https://huggingface.co/ShahirHF/haku-onwakari-small)
   - Architecture: frozen `google/embeddinggemma-2` audio tower (layers 0–11, `303.25M` params, `Apache-2.0`) + 8-layer Transformer CTC head (`59.5M` params, `2×` upsampling to 50 fps).
   - `slim_eg2_audio_trunk.safetensors` (`606.72 MB` bf16) + `polished_head.pt` (`119.03 MB` fp16) = `725.75 MB` standalone PyTorch (`RTF 0.45` on 2 CPU threads). Apps already running EmbeddingGemma 2 or Gemma 4 E2B can attach the `119 MB` head directly to the shared audio tower.

### Core ML (Apple Silicon — Apple M1 MacBook Pro 8 GB, 20.0 s window)

Pre-packaged Core ML `.mlpackage.zip` archives are attached to [GitHub Release v1.0](https://github.com/shershah1024/haku-onwakari/releases/tag/v1.0):

| Model | Package (`.mlpackage` / `.zip`) | Compute Unit | Median / 20 s Window | Speed | Peak RSS | 20-Clip Parity vs PyTorch |
|---|---:|---|---:|---:|---:|---|
| **Haku Onwakari Small Split (`k6`)** | 220.9 + 45.9 MB / 141.0 + 45.3 MB | ANE Trunk (`CPU_AND_NE`, 95.6% ANE) + GPU Head (`CPU_AND_GPU`, 100% GPU) | **214.8 ms** *(120.0 + 91.5 ms, mel→phones)* | **93.1× RT** | **715 MiB** | 13/20 exact, pooled PFER `-0.005 pp` |
| **Haku Onwakari Small Single (`k6`)** | 266.8 MB / 185.9 MB | Metal GPU (`CPU_AND_GPU`, 100% GPU) | **296.0 ms** *(mel→phones)* | **67.6× RT** | 3,896 MiB | 15/20 exact, pooled PFER `-0.053 pp` |
| Haku Onwakari Small Single (`k6`) | 266.8 MB / 185.9 MB | CPU (`CPU_AND_NE`, 100% CPU) | 1,697.0 ms *(mel→phones)* | 11.8× RT | 1,850 MiB | 15/20 exact, pooled PFER `-0.053 pp` |
| Haku Onwakari Small Single (`int8`) | 351.9 MB / 159.5 MB | Metal GPU (`CPU_AND_GPU`, 100% GPU) | 501.4 ms *(mel→phones)* | 39.9× RT | 1,523 MiB | 14/20 exact, pooled PFER `+0.200 pp` |
| **Haku Onwakari Large (`int4_b64_int8h`)** | **763.6 MB / 652.2 MB** | **Metal GPU (`CPU_AND_GPU`, 100% GPU)** | **1,714.4 ms** *(wav→phones)* | **11.7× RT** | **1,729 MiB** | 11/20 exact, pooled PFER `-0.110 pp` |

- **Split Small (`k6`)** runs the audio trunk on the Apple Neural Engine (`1,657/1,733` ops) and the CTC head on Metal GPU (`411/411` ops), using `715 MiB` peak RSS (`warm reload 1.33 s`). In Python `coremltools`, reuse persistent contiguous `float32` input buffers across `trunk.predict()` → `head.predict()` calls.
- **Large (`int4_b64_int8h`)** uses block-64 `int4` for the 24-layer wav2vec2 trunk and per-channel `int8` for the 8-layer Conformer head, positional conv, and CNN frontend.
- **Release SHA-256 checksums:**
  - `onwakari_small_trunk_k6.mlpackage.zip`: `6646071c1c7b0a967518993bb82d728081a8d232ea063e28af68f4b5479f0609`
  - `onwakari_small_head_k6.mlpackage.zip`: `8aada2597b085674a6d820656fc7b68f84eaa30952ffb3f1ae3287b15c84bc30`
  - `onwakari_small_k6.mlpackage.zip`: `19621c2fabc7dc6bec8ed27db3ed72b8afd94d89ed2a2ffa97574faa2d85f10a`
  - `onwakari_small_int8.mlpackage.zip`: `28a03fe6f46a3b00a9eccb4a5151c79a8b4af11b54ed3d5a0eba8e04ae2f0442`
  - `onwakari_large_int4_b64_int8h.mlpackage.zip`: `a33c1011a344270fe2ddea15629918f04152d76000e77da92b69f43eb6bd3dab`

---

## Quick start

```bash
pip install -r requirements.txt
# Optional for the 750 MB NF4 GPU checkpoint of Onwakari Large:
# pip install bitsandbytes

python onwakari_large.py clip_16k.wav
python onwakari_small.py clip_16k.wav
```

**Python — Haku Onwakari Large (CPU or GPU, pure PyTorch INT8):**
```python
import soundfile as sf, torch
from huggingface_hub import hf_hub_download
import onwakari_large

model, vocab, _ = onwakari_large.load_quantized_slim_teacher(
    hf_hub_download("ShahirHF/haku-onwakari-large", "slim_teacher_int8_all.safetensors"),
    "large/slim_config.json", "large/vocab.json",
    variant="int8_all", device="cpu", compute_dtype=torch.float32,
)
wav, sr = sf.read("clip_16k.wav", dtype="float32")  # 16 kHz mono; chunk audio >20 s
logits, flens = model.forward_waveforms([wav])
print(onwakari_large.decode_ctc_greedy(logits, flens, vocab)[0])
```

**Python — Haku Onwakari Small (CPU `RTF 0.45`, or CUDA bf16):**
```python
import soundfile as sf, torch
from huggingface_hub import hf_hub_download
import onwakari_small

model, vocab, _ = onwakari_small.load_slim_student(
    hf_hub_download("ShahirHF/haku-onwakari-small", "slim_eg2_audio_trunk.safetensors"),
    hf_hub_download("ShahirHF/haku-onwakari-small", "polished_head.pt"),
    "small/slim_config.json", "small/vocab.json",
    device="cpu", trunk_dtype=torch.float32,
)
wav, sr = sf.read("clip_16k.wav", dtype="float32")  # 16 kHz mono; chunk audio >20 s
logits, flens = model.forward_waveforms([wav])
print(onwakari_small.decode_ctc_greedy(logits, flens, vocab)[0])
```

---

## Language support

Full 95-language VoxAngeles, FLEURS, Svarah, L2-ARCTIC, Vaani Hindi, and Lahaja Hindi results are available on the interactive **[Per-Language Results page](https://haku.sh/models/onwakari/languages)** and in [LANGUAGES.md](./LANGUAGES.md):

| Tier | Languages & Scope | Notes |
|---|---|---|
| **Works well** | **English** (read & Indian-accented), **Hindi** (Lahaja `5.0%`, Vaani spontaneous `6.8%`, FLEURS `4.4%`), **Telugu** (`8.0–10.0%`), **Bengali** (`8.9–11.6%`), **Marathi** (`9.2–10.2%`), **French** (`5.8–6.7%`), **Spanish** (`5.1%`; filter Large's occasional `"asɛntwaða"` output), **in-training Indo-European & Dravidian languages** (VoxAngeles in-training `10.7–11.3%`), plus **Russian (`6.9%`), Korean (`10.4%`), and Turkish (`4.8%`)** on **Onwakari Small**. | Clean general-purpose IPA transcription. Large leads all tested models on 13 unseen language families (`18.40%`); Small beats Large on Telugu, Bengali, Marathi, Russian, Korean, Turkish, and Arabic. |
| **Use with care** | **German** (`9.7–11.0%`), **Swahili** (`7.0–8.3%`), **Tamil** (`13.3–17.6%`), **Arabic** (`18.0–21.4%`), **Japanese** (`20.7–21.8%` vs `POWSM-CTC` `15.5%` / `PhoneticXeus` `14.5%`), **strong L2 English accents** (`L2-ARCTIC 7.4–7.7%`), **isolated `<1 s` words**, **noisy low-SNR speech**. | Intelligible phone sequences, but vowel length (`ː`), tone marks, and language-specific allophones are dropped or shifted. |
| **Not supported** | **Mandarin (`cmn`, `29–35%` PFER)**, **Wu Chinese** (`33–35%`), **Northwest/Northeast Caucasian** (`abk`, `ady`, `agx`, `cji`), **Salishan / Na-Dene / Siouan / Naduhup** (`col`, `apw`, `lkt`, `cbv`), **breathy-register Austroasiatic** (`brv`). | High error (`20–35%` PFER); collapses retroflexes, ejectives, pharyngeals, breathy vowels, and glottal codas. |

---

## Licences

- **Repository code & Haku Onwakari Large:** **`Apache-2.0`** ([LICENSE](./LICENSE), [NOTICE](./NOTICE)). Commercial use permitted with attribution; zero `CC BY-SA` or `CC BY-NC` training data.
- **Haku Onwakari Small:** **`CC-BY-SA-4.0`** (commercial use permitted with attribution and **ShareAlike**: modified or derivative weights built from the Small head must also be distributed under `CC-BY-SA-4.0`). Its EmbeddingGemma 2 audio trunk is `Apache-2.0`, subject to the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
- Full dataset attributions and provenance: [LICENCES.md](./LICENCES.md) · [MODEL_CARD_LARGE.md](./MODEL_CARD_LARGE.md) · [MODEL_CARD_SMALL.md](./MODEL_CARD_SMALL.md)
