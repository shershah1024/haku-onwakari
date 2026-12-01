---
language:
- multilingual
- en
- es
- hi
- fr
- nl
- pt
- it
- pl
license: apache-2.0
library_name: pytorch
pipeline_tag: automatic-speech-recognition
base_model:
- facebook/omniASR-W2V-3B
- ylacombe/omniASR_W2V_3B_SSL
datasets:
- facebook/multilingual_librispeech
- MushanW/GLOBE
- ai4bharat/IndicVoices
- google/fleurs
- facebook/voxpopuli
- openslr/librispeech_asr
- ai4bharat/Kathbath
- facebook/omnilingual-asr-corpus
tags:
- ipa
- phonetic-transcription
- phone-recognition
- speech
- conformer
- ctc
- omniasr
---

# Haku Onwakari Large

Multilingual, language-agnostic speech-to-IPA (International Phonetic Alphabet) phone recognition in **750 MB** (`NF4`, GPU) or **1.34 GB** (`INT8`, lossless CPU & GPU), under **Apache-2.0**.

*Part of the two-model **Haku Onwakari** family alongside **Haku Onwakari Small** ([MODEL_CARD_SMALL.md](./MODEL_CARD_SMALL.md), compact EmbeddingGemma 2-based model, `CC-BY-SA-4.0`).*

## The name

**音分かり (onwakari)**: understanding sounds. It pairs with [**Haku Kikiwake**](https://github.com/shershah1024/haku-kikiwake) (**聞き分け**, telling 52 languages apart by ear).

## Architecture & checkpoints

- **Backbone:** 24-layer pruned `facebook/omniASR-W2V-3B` (`1.25B` active parameters).
- **Head:** 8-layer Conformer CTC head (`80.63M` parameters, 552-token IPA vocabulary, 50 frames/sec; `1.33B` total active parameters).
- **Training data:** `CC BY 4.0` and `CC0 1.0` speech across 8 open corpora (zero `CC BY-SA` or `CC BY-NC` data). See [LICENCES.md](./LICENCES.md) and [NOTICE](./NOTICE).
- **Checkpoints (hosted on Hugging Face `ShahirHF/haku-onwakari-large`):**
  - `slim_teacher_bnb_nf4_int8h.safetensors` (`749.98 MB`): NF4 4-bit trunk + INT8 head (`1.47 GB` peak VRAM, **`85×` real-time** on NVIDIA T4, `+0.01` to `+0.22 pp` PFER difference vs FP16). Requires CUDA + `bitsandbytes`.
  - `slim_teacher_int8_all.safetensors` (`1,335.42 MB`): pure-PyTorch INT8 trunk + INT8 head (`2.03 GB` peak VRAM, **`77×` real-time** on T4, `≤0.06 pp` max PFER difference vs FP16 across 14 benchmarks). Runs on **CPU or GPU with zero `bitsandbytes`**.

---

## 1. Quick Usage

Install dependencies:
- **Pure-PyTorch INT8 (CPU or GPU):** `pip install -r requirements.txt`
- **750 MB NF4 (CUDA GPU):** also install `bitsandbytes`

```python
import soundfile as sf, torch
from huggingface_hub import hf_hub_download
import onwakari_large

# GPU (750 MB NF4): variant="bnb_nf4_int8h", device="cuda", compute_dtype=torch.float16
# CPU or GPU (1.34 GB INT8, no bitsandbytes): variant="int8_all", device="cpu", compute_dtype=torch.float32
model, vocab, _ = onwakari_large.load_quantized_slim_teacher(
    hf_hub_download("ShahirHF/haku-onwakari-large", "slim_teacher_int8_all.safetensors"),
    "large/slim_config.json",
    "large/vocab.json",
    variant="int8_all", device="cpu", compute_dtype=torch.float32,
)
wav, sr = sf.read("sample_16k.wav", dtype="float32")  # 16 kHz mono; chunk audio >20 s
logits, flens = model.forward_waveforms([wav])
print(onwakari_large.decode_ctc_greedy(logits, flens, vocab)[0])
```

Example output on `svarah/00063` (*"with the leading newspapers such as Bangalore Mirror"*):
`w ɪ ð ð ə l iː d ɪ ŋ n uː z p eɪ p ɚ z s ʌ tʃ ɐ z b æ ŋ ɡ ɐ l oːɹ m ɪɹ ɚ` (identical in `int8_all` and `bnb_nf4_int8h`; `0.0%` Var-PER).

---

## 2. Benchmark Results (PanPhon PFER %, Lower Is Better)

`POWSM-CTC` uses explicit per-language prompts (`<eng>`, `<spa>`, `<hin>`, `<lang>`) and long-form decoding; `Haku Onwakari` runs language-agnostically with no language prompt.

### 2A. Official PRiSM 5-Dataset Suite (`n = 31,454` utterances, `1,089,692` ref phones)

| Model | Licence | Commercial | Size | `PR-vox` *(5,445)* | `PR-tsm` *(2,255)* | `PR-arc` *(3,599)* | `PR-saa` *(1,242)* | `PR-drc` *(18,913)* |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| **Haku Onwakari Large (`int8_all`)** | `Apache-2.0` | **Yes** | 1.34 GB | 13.85 | **22.32** | 10.92 | 9.03 | **17.45** |
| **Haku Onwakari Large (`bnb_nf4`)** | `Apache-2.0` | **Yes** | 750 MB | 13.87 | 22.39 | 10.95 | 9.04 | 17.62 |
| **Haku Onwakari Small** *(b=0)* | `CC-BY-SA-4.0` | **Yes (SA)** | 726 MB | 13.84 | 24.31 | 11.43 | 9.52 | 19.27 |
| `W2V2P-XLSR53` *(live)* [`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) | `Apache-2.0` | Yes | 1.26 GB | 13.89 | 22.93 | 11.38 | **8.98** | 17.60 |
| `POWSM-CTC` *(live, `<eng>`)* [`espnet/powsm_ctc`](https://huggingface.co/espnet/powsm_ctc) | `CC-BY-4.0` | Yes | 1.70 GB | *15.3 (pub)* | *32.2\* (pub)* | **10.34** | 9.25 *(LF)* | *18.1 (pub)* |
| `ZIPA-Large-CCBY` *(pub T3)* [`anyspeech/zipa-large-crctc-500k`](https://huggingface.co/anyspeech/zipa-large-crctc-500k) | `CC-BY-4.0` | Yes | 310 MB int8 | *17.0 (pub)* | *23.7\* (pub)* | *9.7\* (pub)* | *9.0 (pub)* | *18.0 (pub)* |
| `POWSM` *(AR S2T, pub T3)* [`espnet/powsm`](https://huggingface.co/espnet/powsm) | `CC-BY-4.0` | Yes | 1.37 GB | *17.1 (pub)* | — | *11.3\* (pub)* | *27.6 (pub)* | ***17.1** (pub)* |
| `ZIPA-Large-NS` *(pub T3)* [`anyspeech/zipa-large-crctc-ns-800k`](https://huggingface.co/anyspeech/zipa-large-crctc-ns-800k) | `CC-BY-NC-SA-4.0` | No | 310 MB int8 | *17.1 (pub)* | *23.1\* (pub)* | *9.7\* (pub)* | *8.9 (pub)* | ***16.8** (pub)* |
| `PhoneticXeus` *(pub T1)* [`changelinglab/PhoneticXeus`](https://huggingface.co/changelinglab/PhoneticXeus) | `CC-BY-NC-SA-4.0` | No | 2.30 GB | *14.4 (pub)* | *21.9\* (pub)* | *9.9\* (pub)* | ***8.5** (pub)* | ***16.8** (pub)* |

*\*Split parity note: Live `W2V2P-XLSR53` matches PRiSM Table 3 within `0.01–0.30 pp` on `PR-vox`, `PR-saa`, and `PR-drc`. On `PR-arc` and `PR-tsm`, public Hugging Face exports differ from PRiSM's internal Kaldi splits, so compare live-scored rows directly there.*

**Key PRiSM paired bootstrap 95% CIs (2,000 resamples; negative = first model better):**
- `Large int8_all − W2V2P`: `PR-vox` `-0.04 [-0.50, +0.39]` (tie), `PR-tsm` **`-0.61 [-1.15, -0.09]`**, `PR-arc` **`-0.46 [-0.61, -0.31]`**, `PR-saa` `+0.05 [-0.06, +0.17]` (tie), `PR-drc` **`-0.15 [-0.24, -0.07]`**.
- `Large int8_all − Small`: `PR-vox` `+0.01 [-0.37, +0.39]` (tie), `PR-tsm` **`-1.99 [-2.49, -1.47]`**, `PR-arc` **`-0.51 [-0.62, -0.41]`**, `PR-saa` **`-0.49 [-0.56, -0.41]`**, `PR-drc` **`-1.82 [-1.90, -1.74]`**.
- `Large fp16 − POWSM-CTC <eng>`: `PR-arc` **`+0.58 [+0.44, +0.70]`** *(POWSM-CTC ahead)*; `PR-saa` **`-0.21 [-0.29, -0.12]`** *(Large ahead)*.

### 2B. Multilingual & Accented-English Suite (`n = 9,820` clips, shared PanPhon normalisation)

| Model | Licence | Commercial | Vox *(5,420)* | Svarah *(400)* | L2-ARCTIC *(3,000)* | L2A Coach F1 / FAR | FL `en` *(300)* | FL `es` *(300)* | FL `hi` *(100)* | FL `de/sw/tr` *(300)* |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Haku Onwakari Large (`int8_all`)** | `Apache-2.0` | **Yes** | 13.77 | **5.99** | 7.39 | 0.2709 / 8.06% | **3.16** | 4.98 | **4.30** | 8.35 *(9.5/7.0/8.4)* |
| **Haku Onwakari Large (`bnb_nf4`)** | `Apache-2.0` | **Yes** | 13.81 | **6.02** | 7.42 | 0.2747 / 8.15% | **3.19** | 5.07 | **4.40** | 8.44 *(9.7/7.0/8.5)* |
| **Haku Onwakari Small** | `CC-BY-SA-4.0` | **Yes (SA)** | 13.80 | 8.64 | 7.66 | 0.3155 / 11.42% | 5.43 | 5.14 | 6.38 | *8.20‡* *(11.0/8.3/4.8)* |
| `ZIPA-Large-CCBY` [`anyspeech/zipa-large-crctc-500k`](https://huggingface.co/anyspeech/zipa-large-crctc-500k) | `CC-BY-4.0` | Yes | 17.13 | 8.35 | **6.59** | 0.2862 / 8.71% | 6.00 | 5.96 | 10.82 | **7.74**\* |
| `POWSM-CTC` *(`<lang>` LF)* [`espnet/powsm_ctc`](https://huggingface.co/espnet/powsm_ctc) | `CC-BY-4.0` | Yes | 15.60 `<unk>` | 9.48 `<eng>` | 7.31 `<eng>` | 0.3025 / 10.23% | 6.61 `<eng>` | **3.87** `<spa>` | 10.99 `<hin>` | *9.3 / 5.6 / 4.2\** |
| `W2V2P-XLSR53` [`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) | `Apache-2.0` | Yes | 13.84 | 12.78 | 8.16 | **0.3736** / 15.64% | 7.79 | 5.00 | 14.14 | 9.48 *(de trained)* |
| `ZIPA-Large-NS` [`anyspeech/zipa-large-crctc-ns-800k`](https://huggingface.co/anyspeech/zipa-large-crctc-ns-800k) | `CC-BY-NC-SA-4.0` | No | 17.50 | 8.09 | **6.47** | 0.2761 / **7.97%** | 5.82 | 5.50 | 10.40 | 7.55\* |
| `ZIPA-Small-NS` [`anyspeech/zipa-small-crctc-ns-700k`](https://huggingface.co/anyspeech/zipa-small-crctc-ns-700k) | `CC-BY-NC-SA-4.0` | No | 15.68 | 8.37 | 6.83 | 0.2847 / 8.67% | 6.01 | 5.52 | 10.39 | 7.90\* |
| `PhoneticXeus` [`changelinglab/PhoneticXeus`](https://huggingface.co/changelinglab/PhoneticXeus) | `CC-BY-NC-SA-4.0` | No | **13.59** | 9.15 | 6.83 | 0.2488 / 10.29% | 6.13 | 5.28 | 11.43 | **7.36**\* |

*Checkpoint selection note: Large's released checkpoint was chosen using Svarah and VoxAngeles scores, so its numbers on those two sets are optimistic; the unselected final checkpoint scored `6.46–6.69%` on Svarah and `14.64%` on VoxAngeles.*

*\*`ZIPA`, `POWSM-CTC`, and `PhoneticXeus` trained on `IPAPack++` which includes `de`, `sw`, and `tr`; Onwakari Large held out all three. ‡Onwakari Small saw `de/sw/tr` during training.*

### 2C. Unseen-Corpus Hindi & 10 Additional Languages (`n = 50` clips/language, `600` clips)

Reference IPA generated via `espeak-ng` from human transcripts (`Vaani` and `Lahaja` Hindi have zero corpus overlap with training; `Telugu`, `Bengali`, `Marathi`, `Arabic`, `Russian`, `Japanese` have zero FLEURS overlap for Onwakari Large).

| Set (`n=50`) | Large Source | Large NF4 | Small | POWSM `<lang>` | W2V2P | ZIPA-CCBY | Xeus (NC) | Large vs best commercial (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Vaani Hindi** (`CC-BY-4.0`) | different-source | **6.80%** | **6.82%** | 14.40% `<hin>` | 16.99% | 14.34% | 15.00% | `-7.53 [-8.60, -6.47]` (**best**) |
| **Lahaja Hindi** (`MIT`) | different-source | **5.02%** | **4.98%** | 11.96% `<hin>` | 12.74% | 10.24% | 11.22% | `-5.22 [-6.18, -4.19]` (**best**) |
| **Telugu** (`fleurs_te`) | different-source | **9.97%** | **7.98%** | 11.73% `<tel>` | 13.63% | 13.14% | 12.17% | `-1.77 [-2.54, -1.03]` (**best**) |
| **Bengali** (`fleurs_bn`) | different-source | **11.57%** | **8.91%** | 13.75% `<ben>` | 13.13% | 15.38% | 12.73% | `-1.57 [-2.77, -0.26]` (**best**) |
| **Marathi** (`fleurs_mr`) | different-source | **10.16%** | **9.18%** | 15.03% `<mar>` | 15.59% | 13.73% | 13.60% | `-3.57 [-4.31, -2.80]` (**best**) |
| **Tamil** (`fleurs_ta`) | same-corpus | 17.57% | 13.30% | 14.10% `<tam>` | 19.08% | **11.96%** | 14.89% | `+5.61 [+4.31, +6.78]` (behind) |
| **French** (`fleurs_fr`) | same-corpus | **5.78%** | 6.71% | 11.83% `<fra>` | 7.32% | 14.03% | 6.61% | `-1.54 [-2.96, -0.09]` (**best**) |
| **Russian** (`fleurs_ru`) | different-source | 12.08% | **6.91%** | 8.28% `<rus>` | 12.81% | 8.76% | 7.48% | `+3.80 [+2.57, +5.21]` (behind) |
| **Korean** (`fleurs_ko`) | same-corpus | 16.13% | **10.37%** | 11.48% `<kor>` | 17.96% | 15.09% | 13.24% | `+4.65 [+3.76, +5.61]` (behind) |
| **Arabic** (`fleurs_ar`) | different-source | 21.38% | **18.00%** | 20.47% `<ara>` | 21.74% | 19.81% | 18.90% | `+1.57 [+0.24, +3.43]` (behind) |
| **Japanese** (`fleurs_ja`) | different-source | 20.67% | 21.79% | **15.48%** `<jpn>` | 21.49% | 17.99% | 14.52% | `+5.19 [+4.38, +6.07]` (behind) |
| **Mandarin** (`fleurs_cmn`) | same-corpus | 29.08% | 34.72% | 18.31% `<cmn>` | **17.48%** | 18.39% | 18.14% | `+11.60 [+10.55, +12.61]` (behind) |

---

## 3. Language Support & Known Limitations

Full 95-language tables and hand-read output examples are on the **[Per-Language Results page](https://haku.sh/models/onwakari/languages)** and in [LANGUAGES.md](./LANGUAGES.md).

| Tier | Languages / Scope | Practical Guidance |
|---|---|---|
| **Works well** | **English** (read, Svarah Indian English `6.02%`, FLEURS `3.19%`), **Hindi** (`5.02%` Lahaja, `6.80%` spontaneous Vaani, `4.40%` FLEURS), **Telugu / Bengali / Marathi** (`9.97% / 11.57% / 10.16%`), **French** (`5.78%`), **Spanish** (`5.07%`; filter `"asɛntwaða"` artifact), **in-training Indo-European & Dravidian languages** (VoxAngeles in-training `11.33%`), **simple CV unseen languages** (`eus` Basque `3.85%`, `fub`, `dyo`, `bem`, `cha`). | Strong general-purpose phonetic transcription on clean speech (`18.40%` #1 overall on 13 unseen language families in VoxAngeles). |
| **Use with care** | **German, Swahili, Turkish, Russian, Korean, Tamil, Japanese, Arabic** (`de 9.65%`, `sw 7.00%`, `tr 8.45%`, `ru 12.08%`, `ko 16.13%`, `ta 17.57%`, `ja 20.67%`, `ar 21.38%` — `Haku Onwakari Small` or language-prompted `POWSM-CTC` are stronger on `ru/ko/tr/ar/ta/ja`), **strong L2 English accents** (`L2-ARCTIC 7.42%`), **isolated `<1 s` words**. | Phonemes are intelligible, but vowel length (`ː`), palatalization (`ʲ`), tone marks, and language-specific allophones are dropped or shifted. |
| **Not supported** | **Mandarin & Wu Chinese** (`cmn 29.08%`, `wuu 33.21%`), **Northwest/Northeast Caucasian** (`abk`, `ady`, `agx`, `cji`), **Salishan / Na-Dene / Siouan / Naduhup** (`col`, `apw`, `lkt`, `cbv`), **breathy-register Austroasiatic** (`brv`), **labial-velar / retroflex-vowel micro-languages** (`kye`, `bfq`). | High error (`20–35%` PFER); collapses retroflexes, ejectives, pharyngeals, breathy vowels, and glottal codas. |

### Known Limitations

1. **Vowel length over-marking (`ː`) & rare-symbol gaps:** Emits `ː` on `8.8%` of VoxAngeles tokens vs `4.8%` in human references. Only `147/552` vocabulary symbols are actively emitted — rare phones (`ʔ, χ, q, ħ, ʕ, ɽ, t̪, d̪, ã, ĩ, õ`) are absent or near-zero.
2. **Low-SNR background noise:** RMS-normalises waveforms before encoding (gain-invariant on clean audio from `-40` to `+20 dB`), but heavy background noise (`<15 dB` SNR) degrades output severely (`~25%` PFER).
3. **Standalone L2 pronunciation coaching (`11/51`):** Strong SSL prior auto-corrects subtle learner slips back to canonical English. Across L2-ARCTIC (`n=3,000`), Recall is `22.7–23.1%` (`F1 = 0.2709–0.2747`, `FAR = 8.1%`); on 10 hand-audited learner clips, it caught `11/51` annotated errors.
4. **G2P label artifacts:** Inherits `espeak-ng` English conventions (`to → t ə`, `oːɹ`, `ᵻ`, non-rhotic `ɜː`), emits `"asɛntwaða"` on `25/300` FLEURS Spanish clips, emits a rare Indic letter-name hallucination on Badaga `vox/bfq-003-004`, and fails on Mandarin (`cmn`).
5. **Long audio (>20 s):** Chunk longer audio on low-energy boundaries.

---

## 4. Licence & Attribution

Released under **`Apache-2.0`** ([LICENSE](./LICENSE), [NOTICE](./NOTICE), [LICENCES.md](./LICENCES.md)). Commercial use is permitted with attribution to Meta (`facebook/omniASR-W2V-3B`), `ylacombe/omniASR_W2V_3B_SSL`, and the 8 training corpora. `espeak-ng` (GPL-3.0) was used offline during training label generation only and is not bundled.
