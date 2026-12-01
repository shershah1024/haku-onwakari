# Licences & Provenance — Haku Onwakari

**Date verified:** 2026-12-01  
No audio, transcripts, or text from any dataset below is included in this release; only code, configs, evaluation summaries, and (on Hugging Face) model weights.

## Summary

| Model | Release Licence | Commercial Use? | ShareAlike Duty? | Audio Backbone |
|---|---|:---:|:---:|---|
| **Haku Onwakari Large** (3B-pruned, 24L + 8L Conformer) | **`Apache-2.0`** | **Yes** | **No** | `facebook/omniASR-W2V-3B` (`Apache-2.0`) |
| **Haku Onwakari Small** (EG2 audio tower + 8L Transformer) | **`CC-BY-SA-4.0`** | **Yes** | **Yes** (modified/derived weights must use `CC-BY-SA-4.0`) | `google/embeddinggemma-2` (`Apache-2.0`) |

## Base models

| Model | Base Model & Link | Verified Licence | Attribution & Modification Duties |
|---|---|---|---|
| **Haku Onwakari Large** | [`facebook/omniASR-W2V-3B`](https://huggingface.co/facebook/omniASR-W2V-3B) via [`ylacombe/omniASR_W2V_3B_SSL`](https://huggingface.co/ylacombe/omniASR_W2V_3B_SSL) | **`Apache-2.0`** (not gated) | Retain `Copyright 2025 (c) Meta Platforms, Inc. and affiliates.` and `LICENSE`; state modifications (60L→24L pruning, 8L Conformer head, INT8/NF4 quantization). Not made or endorsed by Meta. |
| **Haku Onwakari Small** | [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2) (rev `f9972ac`, identical audio tower to [`google/gemma-4-E2B`](https://huggingface.co/google/gemma-4-E2B)) | **`Apache-2.0`** (not gated) | Retain Google copyright and `LICENSE`; state modifications (kept audio tower L0–L11 + mel buffers only). Use must follow the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy). Not made or endorsed by Google. |

## Training data

| # | Dataset & Link | Large | Small | Licence | Commercial OK? | Notes |
|---:|---|:---:|:---:|---|:---:|---|
| 1 | [Multilingual LibriSpeech](https://huggingface.co/datasets/facebook/multilingual_librispeech) | Yes | Yes | `CC BY 4.0` | Yes | Speech attribution |
| 2 | [GLOBE](https://huggingface.co/datasets/MushanW/GLOBE) | Yes | Yes | `CC0 1.0` | Yes | Speech attribution |
| 3 | [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) | Yes | Yes | `CC BY 4.0` | Yes | Speech attribution |
| 4 | [FLEURS](https://huggingface.co/datasets/google/fleurs) | Yes | Yes | `CC BY 4.0` | Yes | Training split only |
| 5 | [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) | Yes | Yes | `CC0 1.0` + EP notice | Yes | Commercial reuse permitted with European Parliament source notice |
| 6 | [LibriSpeech ASR](https://huggingface.co/datasets/openslr/librispeech_asr) | Yes | Yes | `CC BY 4.0` | Yes | Speech attribution |
| 7 | [Kathbath](https://huggingface.co/datasets/ai4bharat/Kathbath) | Yes | Yes | `CC BY 4.0` / `CC0` | Yes (with caveat) | README includes raw IndicCorp text ownership disclaimer |
| 8 | [Omnilingual ASR Corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus) | Yes | Yes | `CC BY 4.0` | Yes | Speech attribution |
| 9 | WaxalNLP (`CC BY-SA 4.0` subsets), Sunbird SALT, Edinburgh EdAcc *(Small ONLY)* | **No** | **Yes** | **`CC BY-SA 4.0`** | **Yes (ShareAlike)** | Included in Small's training lineage (not used in Large); this is why Small ships under `CC-BY-SA-4.0`. |

## External tools (not bundled)

- **`espeak-ng`** (`GPL-3.0`, [COPYING](https://github.com/espeak-ng/espeak-ng/blob/master/COPYING)): used offline during preparation of phonetic labels; unused at inference and never bundled. Comparable models trained on `espeak-ng` labels (such as `facebook/wav2vec2-xlsr-53-espeak-cv-ft`) ship under `Apache-2.0`. We disclose this plainly because `espeak-ng`'s pronunciation dictionaries are GPL-3.0.
- **`panphon`** (`MIT`, [PyPI](https://pypi.org/project/panphon/)): 24-dim articulatory feature tables used for PanPhon PFER evaluation.
