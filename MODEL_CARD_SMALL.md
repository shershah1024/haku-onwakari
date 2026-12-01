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
license: cc-by-sa-4.0
library_name: pytorch
pipeline_tag: automatic-speech-recognition
base_model:
- google/embeddinggemma-2
tags:
- ipa
- phonetic-transcription
- phone-recognition
- speech
- embeddinggemma
- ctc
---

# Haku Onwakari Small

Compact, language-agnostic multilingual speech-to-IPA phone recognition built on EmbeddingGemma 2's audio encoder (`362.8M` parameters; **`RTF 0.45` on 2 CPU threads**), under **CC-BY-SA-4.0**.

*Part of the two-model **Haku Onwakari** family alongside **Haku Onwakari Large** ([MODEL_CARD_LARGE.md](./MODEL_CARD_LARGE.md), 3B-pruned model, `Apache-2.0`).*

## The name

**音分かり (onwakari)**: understanding sounds. It pairs with [**Haku Kikiwake**](https://github.com/shershah1024/haku-kikiwake) (**聞き分け**, telling 52 languages apart by ear).

## Architecture & files

- **Audio trunk (`slim_eg2_audio_trunk.safetensors`, `606.72 MB` bf16, `Apache-2.0`):** Frozen `google/embeddinggemma-2` causal audio tower (layers 0–11, `303.25M` parameters, 25 frames/sec, identical audio tower to `google/gemma-4-E2B`).
- **IPA head (`polished_head.pt`, `119.03 MB` fp16, `CC-BY-SA-4.0`):** 8-layer Transformer CTC head (`59.5M` parameters, `2×` upsampling to 50 frames/sec, 552-token IPA vocabulary).
- **Combined standalone PyTorch bundle:** `725.75 MB` (`362.8M` total parameters; hosted on Hugging Face `ShahirHF/haku-onwakari-small`). Apps that already load `google/embeddinggemma-2` or `google/gemma-4-E2B` can attach the `119 MB` head directly with zero extra audio-encoder compute.
- **When to choose Small over Large:**
  - **Fast pure-PyTorch CPU inference** (`RTF 0.45` on 2 CPU threads, zero `bitsandbytes`).
  - **Broader language performance:** beats Onwakari Large and every tested rival on **Telugu** (`7.98%`), **Bengali** (`8.91%`), **Marathi** (`9.18%`), **Russian** (`6.91%`), **Korean** (`10.37%`), and **Arabic** (`18.00%`), and avoids Large's Spanish `"asɛntwaða"` artifact.
  - **Second to `wav2vec2-phoneme` (`W2V2P-XLSR53`) on L2-ARCTIC learner error F1** (`0.3155` overall across all 6 speaker L1s vs `W2V2P-XLSR53` `0.3736`, ahead of `POWSM-CTC <eng>` `0.3025`, `ZIPA-Large-CCBY` `0.2862`, and `Onwakari Large` `0.2747`).
  - *Trade-offs:* trails Large on `Svarah` (`+2.62 pp`), `PR-drc` DoReCo (`+1.65–1.82 pp`), `PR-tsm` Tusom (`+1.92–1.99 pp`), and `FLEURS en/hi` (`+2.0–2.2 pp`).

---

## 1. Quick Usage

Install dependencies: `pip install -r requirements.txt`

```python
import soundfile as sf, torch
from huggingface_hub import hf_hub_download
import onwakari_small

model, vocab, _ = onwakari_small.load_slim_student(
    hf_hub_download("ShahirHF/haku-onwakari-small", "slim_eg2_audio_trunk.safetensors"),
    hf_hub_download("ShahirHF/haku-onwakari-small", "polished_head.pt"),
    "small/slim_config.json",
    "small/vocab.json",
    device="cpu", trunk_dtype=torch.float32,  # or device="cuda", trunk_dtype=torch.bfloat16
)
wav, sr = sf.read("sample_16k.wav", dtype="float32")  # 16 kHz mono; chunk audio >20 s
logits, flens = model.forward_waveforms([wav])
print(onwakari_small.decode_ctc_greedy(logits, flens, vocab)[0])
```

**CPU benchmark:** On an `8.82 s` Hindi clip (Linux CPU, 2 threads, `float32`), inference takes **`3.95 s` (`RTF = 0.45`)**:
`j ə h | ʃ ʌ h ə ɾ | d eː ʃ | k eː | b aː k i | ʃ ʌ h ə ɾ õ | s eː | ʌ l ə ɡ | h ɛː | kː j õ k ɪ | j eː | k ɪ s i | ʌ pʰ ɾ iː k i | ʃ ʌ h ə ɾ | k i | b ə ɟ aː eː | ʌ ɾ ə b | ʃ ʌ h ə ɾ | l ʌ ɡ t aː | h ɛː`

---

## 2. Benchmark Results (PanPhon PFER %, Lower Is Better)

### 2A. Official PRiSM 5-Dataset Suite (`n = 31,454` utterances, `1,089,692` ref phones)

| Model | Licence | Commercial | Size | `PR-vox` *(5,445)* | `PR-tsm` *(2,255)* | `PR-arc` *(3,599)* | `PR-saa` *(1,242)* | `PR-drc` *(18,913)* |
|---|---|:---:|---:|---:|---:|---:|---:|---:|
| **Haku Onwakari Small** *(b=0)* | `CC-BY-SA-4.0` | **Yes (SA)** | 726 MB | 13.84 | 24.31 | 11.43 | 9.52 | 19.27 |
| *Haku Onwakari Small (b=-0.5)* | `CC-BY-SA-4.0` | **Yes (SA)** | 726 MB | — | 23.37 | — | — | 18.15 |
| **Haku Onwakari Large (`int8_all`)** | `Apache-2.0` | **Yes** | 1.34 GB | 13.85 | **22.32** | 10.92 | 9.03 | **17.45** |
| **Haku Onwakari Large (`bnb_nf4`)** | `Apache-2.0` | **Yes** | 750 MB | 13.87 | 22.39 | 10.95 | 9.04 | 17.62 |
| `W2V2P-XLSR53` *(live)* [`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) | `Apache-2.0` | Yes | 1.26 GB | 13.89 | 22.93 | 11.38 | **8.98** | 17.60 |
| `POWSM-CTC` *(live, `<eng>`)* [`espnet/powsm_ctc`](https://huggingface.co/espnet/powsm_ctc) | `CC-BY-4.0` | Yes | 1.70 GB | *15.3 (pub)* | *32.2\* (pub)* | **10.34** | 9.25 *(LF)* | *18.1 (pub)* |
| `ZIPA-Large-CCBY` *(pub T3)* [`anyspeech/zipa-large-crctc-500k`](https://huggingface.co/anyspeech/zipa-large-crctc-500k) | `CC-BY-4.0` | Yes | 310 MB int8 | *17.0 (pub)* | *23.7\* (pub)* | *9.7\* (pub)* | *9.0 (pub)* | *18.0 (pub)* |
| `POWSM` *(AR S2T, pub T3)* [`espnet/powsm`](https://huggingface.co/espnet/powsm) | `CC-BY-4.0` | Yes | 1.37 GB | *17.1 (pub)* | — | *11.3\* (pub)* | *27.6 (pub)* | ***17.1** (pub)* |
| `ZIPA-Large-NS` *(pub T3)* [`anyspeech/zipa-large-crctc-ns-800k`](https://huggingface.co/anyspeech/zipa-large-crctc-ns-800k) | `CC-BY-NC-SA-4.0` | No | 310 MB int8 | *17.1 (pub)* | *23.1\* (pub)* | *9.7\* (pub)* | *8.9 (pub)* | ***16.8** (pub)* |
| `PhoneticXeus` *(pub T1)* [`changelinglab/PhoneticXeus`](https://huggingface.co/changelinglab/PhoneticXeus) | `CC-BY-NC-SA-4.0` | No | 2.30 GB | *14.4 (pub)* | *21.9\* (pub)* | *9.9\* (pub)* | ***8.5** (pub)* | ***16.8** (pub)* |

*(Decode tip: subtracting `0.5` from the CTC `<blank>` logit lowers Small's PFER on fieldwork speech — DoReCo `19.27% → 18.15%`, Tusom `24.31% → 23.37%` — while `b=0` is better for English L2 learner feedback.)*

### 2B. Multilingual & Accented-English Suite (`n = 9,820` clips, shared PanPhon normalisation)

| Model | Licence | Commercial | Vox *(5,420)* | Svarah *(400)* | L2-ARCTIC *(3,000)* | L2A Coach F1 / FAR | FL `en` *(300)* | FL `es` *(300)* | FL `hi` *(100)* | FL `de/sw/tr` *(300)* |
|---|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Haku Onwakari Small** | `CC-BY-SA-4.0` | **Yes (SA)** | 13.80 | 8.64 | 7.66 | 0.3155 / 11.42% | 5.43 | 5.14 | 6.38 | *8.20‡* *(11.0/8.3/4.8)* |
| **Haku Onwakari Large (`int8_all`)** | `Apache-2.0` | **Yes** | 13.77 | **5.99** | 7.39 | 0.2709 / 8.06% | **3.16** | 4.98 | **4.30** | 8.35 *(9.5/7.0/8.4)* |
| **Haku Onwakari Large (`bnb_nf4`)** | `Apache-2.0` | **Yes** | 13.81 | **6.02** | 7.42 | 0.2747 / 8.15% | **3.19** | 5.07 | **4.40** | 8.44 *(9.7/7.0/8.5)* |
| `ZIPA-Large-CCBY` [`anyspeech/zipa-large-crctc-500k`](https://huggingface.co/anyspeech/zipa-large-crctc-500k) | `CC-BY-4.0` | Yes | 17.13 | 8.35 | **6.59** | 0.2862 / 8.71% | 6.00 | 5.96 | 10.82 | **7.74**\* |
| `POWSM-CTC` *(`<lang>` LF)* [`espnet/powsm_ctc`](https://huggingface.co/espnet/powsm_ctc) | `CC-BY-4.0` | Yes | 15.60 `<unk>` | 9.48 `<eng>` | 7.31 `<eng>` | 0.3025 / 10.23% | 6.61 `<eng>` | **3.87** `<spa>` | 10.99 `<hin>` | *9.3 / 5.6 / 4.2\** |
| `W2V2P-XLSR53` [`facebook/wav2vec2-xlsr-53-espeak-cv-ft`](https://huggingface.co/facebook/wav2vec2-xlsr-53-espeak-cv-ft) | `Apache-2.0` | Yes | 13.84 | 12.78 | 8.16 | **0.3736** / 15.64% | 7.79 | 5.00 | 14.14 | 9.48 |
| `ZIPA-Large-NS` [`anyspeech/zipa-large-crctc-ns-800k`](https://huggingface.co/anyspeech/zipa-large-crctc-ns-800k) | `CC-BY-NC-SA-4.0` | No | 17.50 | 8.09 | **6.47** | 0.2761 / **7.97%** | 5.82 | 5.50 | 10.40 | 7.55\* |
| `PhoneticXeus` [`changelinglab/PhoneticXeus`](https://huggingface.co/changelinglab/PhoneticXeus) | `CC-BY-NC-SA-4.0` | No | **13.59** | 9.15 | 6.83 | 0.2488 / 10.29% | 6.13 | 5.28 | 11.43 | **7.36**\* |

### 2C. Unseen-Corpus Hindi & 10 Additional Languages (`n = 50` clips/language, `600` clips)

| Set (`n=50`) | Small Source | Small | Large NF4 | POWSM `<lang>` | W2V2P | ZIPA-CCBY | Xeus (NC) | Small vs best commercial (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Vaani Hindi** (`CC-BY-4.0`) | different-source | **6.82%** | **6.80%** | 14.40% `<hin>` | 16.99% | 14.34% | 15.00% | `-7.52 [-8.48, -6.57]` (**best**) |
| **Lahaja Hindi** (`MIT`) | different-source | **4.98%** | **5.02%** | 11.96% `<hin>` | 12.74% | 10.24% | 11.22% | `-5.26 [-6.29, -4.18]` (**best**) |
| **Telugu** (`fleurs_te`) | same-corpus | **7.98%** | 9.97% | 11.73% `<tel>` | 13.63% | 13.14% | 12.17% | `-3.75 [-4.57, -2.96]` (**best**) |
| **Bengali** (`fleurs_bn`) | same-corpus | **8.91%** | 11.57% | 13.75% `<ben>` | 13.13% | 15.38% | 12.73% | `-4.22 [-5.20, -3.15]` (**best**) |
| **Marathi** (`fleurs_mr`) | same-corpus | **9.18%** | 10.16% | 15.03% `<mar>` | 15.59% | 13.73% | 13.60% | `-4.55 [-5.34, -3.69]` (**best**) |
| **Tamil** (`fleurs_ta`) | same-corpus | 13.30% | 17.57% | 14.10% `<tam>` | 19.08% | **11.96%** | 14.89% | `+1.34 [+0.38, +2.30]` (behind) |
| **French** (`fleurs_fr`) | same-corpus | 6.71% | **5.78%** | 11.83% `<fra>` | 7.32% | 14.03% | 6.61% | `-0.61 [-1.50, +0.27]` (tied) |
| **Russian** (`fleurs_ru`) | same-corpus | **6.91%** | 12.08% | 8.28% `<rus>` | 12.81% | 8.76% | 7.48% | `-1.37 [-2.04, -0.68]` (**best**) |
| **Korean** (`fleurs_ko`) | same-corpus | **10.37%** | 16.13% | 11.48% `<kor>` | 17.96% | 15.09% | 13.24% | `-1.11 [-1.91, -0.36]` (**best**) |
| **Arabic** (`fleurs_ar`) | same-corpus | **18.00%** | 21.38% | 20.47% `<ara>` | 21.74% | 19.81% | 18.90% | `-1.81 [-2.67, -0.97]` (**best**) |
| **Japanese** (`fleurs_ja`) | same-corpus | 21.79% | 20.67% | **15.48%** `<jpn>` | 21.49% | 17.99% | 14.52% | `+6.31 [+5.53, +7.18]` (behind) |
| **Mandarin** (`fleurs_cmn`) | same-corpus | 34.72% | 29.08% | 18.31% `<cmn>` | **17.48%** | 18.39% | 18.14% | `+17.24 [+16.15, +18.32]` (behind) |

---

## 3. Language Support & Known Limitations

Full 95-language tables and hand-read examples are on the **[Per-Language Results page](https://haku.sh/models/onwakari/languages)** and in [LANGUAGES.md](./LANGUAGES.md).

| Tier | Languages / Scope | Practical Guidance |
|---|---|---|
| **Works well** | **Hindi** (`4.98%` Lahaja, `6.82%` spontaneous Vaani, `6.38%` FLEURS), **Telugu / Bengali / Marathi** (`7.98% / 8.91% / 9.18%` — #1 overall), **English** (`FLEURS 5.43%`, `Svarah 8.64%`), **Spanish** (`5.14%`), **French** (`6.71%`), **Russian** (`6.91%` — #1 overall, captures `ʲ`), **Turkish** (`4.76%`), **Korean** (`10.37%` — #1 overall), **simple CV unseen languages** (`eus 3.16%`, `bem 3.81%`, `fub 4.95%`). | Fast on CPU (`RTF 0.45`) and second to `wav2vec2-phoneme` (`0.289–0.484`) on L2-ARCTIC learner error F1 across all 6 speaker L1s (`0.169–0.414`). |
| **Use with care** | **German, Swahili, Tamil, Arabic, Japanese** (`de 11.04%`, `sw 8.33%`, `ta 13.30%`, `ar 18.00%`, `ja 21.79%` — `PhoneticXeus`/`POWSM-CTC` are stronger on `ja`), **strong L2 English accents** (`L2-ARCTIC 7.66%`), **unseen language families** (13 families `20.02%` vs Large `18.40%`), **low-resource fieldwork speech** (`PR-drc 19.27%` at `b=0`; use `b=-0.5` → `18.15%`). | Trails Onwakari Large on Svarah, DoReCo, Tusom, and FLEURS `en/hi`; sensitive to very quiet raw waveforms. |
| **Not supported** | **Mandarin & Wu Chinese** (`cmn 34.72%`, `wuu 35.01%`), **Salishan / Naduhup / Northwest Caucasian** (`col`, `cbv`, `ady`), **breathy-register Austroasiatic** (`brv`). | High error (`25–35%` PFER); collapses Mandarin retroflexes/aspiration, inserts vowels into ejective clusters, and drops pharyngeals/glottal codas. |

### Known Limitations

1. **CTC blank-deletion bias on low-resource fieldwork speech:** On DoReCo (`PR-drc`), Small deletes more phones than `W2V2P` (`15.35%` vs `11.86%`). Applying blank logit bias `b = -0.5` recovers `-1.12 pp` on DoReCo (`18.15%`) and `-0.86 pp` on Tusom (`23.37%`).
2. **Input level sensitivity & noise:** `onwakari_small.py` computes `log(mel + 1e-3)` on raw waveforms without RMS normalisation — very quiet recordings (`-40 dB`) degrade `+1.68 pp`, and low-SNR noisy speech (`<15 dB`) degrades severely (`25–29%` PFER). Peak- or RMS-normalise quiet clips before inference.
3. **Symbol gaps & `espeak-ng` conventions:** Actively emits `153/552` tokens (`ʔ, χ, t̪, d̪, ħ, ʕ, ɽ, ã, ĩ, õ, q, ɕ` are absent or near-zero) and inherits `espeak-ng` English conventions (`to → t ə`, `oːɹ`, `ᵻ`, `ː`).
4. **Long audio (>20 s):** Chunk audio longer than 20 s on low-energy boundaries.

---

## 4. Licence & Attribution

- **Combined Small release & `polished_head.pt`:** **`CC-BY-SA-4.0`** (released under `CC-BY-SA-4.0` because training incorporated `CC BY-SA 4.0` speech sources; commercial use is permitted with attribution and **ShareAlike**: modified or derivative weights must be distributed under `CC-BY-SA-4.0`).
- **Audio trunk (`slim_eg2_audio_trunk.safetensors`):** **`Apache-2.0`** ([`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2), rev `f9972ac`), subject to the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). Not made, endorsed, or supported by Google.
- Full dataset attributions: [LICENCES.md](./LICENCES.md) and [NOTICE](./NOTICE).
