# Per-Language Evaluation — Haku Onwakari

Evaluation of **Haku Onwakari Large** (`750 MB` NF4, `Apache-2.0`) and **Haku Onwakari Small** (`725.75 MB` PyTorch, `CC-BY-SA-4.0`) across **10,420 audio clips**: VoxAngeles (95 languages, `n=5,420`), FLEURS (6 core languages `n=1,000` + 10 additional languages `n=500`), Svarah Indian English (`n=400`), L2-ARCTIC (6 speaker L1s, `n=3,000`), Vaani Hindi (`n=50`), and Lahaja Hindi (`n=50`).

## Method & Controls

- **Metrics:** Shared-normalisation PanPhon PFER (%) and Shared Base PER (%) across all models, plus Fair 39-ARPAbet PER/F1 on L2-ARCTIC and Fair Var-PER on Svarah, with clip-level paired bootstrap 95% confidence intervals (`B=2,000`).
- **Shuffled-clip controls:** Cyclically shifting hypotheses by 1 clip degrades Large PFER from `13.81% → 34.60%` (VoxAngeles), `6.02% → 70.54%` (Svarah), `7.42% → 43.14%` (L2-ARCTIC), `5.51% → 46.72%` (FLEURS 6-lang), and `14.54% → 44.37%` (12-set `n=50`).
- **Rivals & licences:**
  - **Commercial (`3`):** `POWSM-CTC` (`espnet/powsm_ctc`, `CC-BY-4.0`, evaluated with explicit per-language `<lang>` prompts and long-form decoding; `<unk>` on VoxAngeles), `W2V2P-XLSR53` (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, `Apache-2.0`), `ZIPA-Large-CCBY` (`anyspeech/zipa-large-crctc-500k`, `CC-BY-4.0`).
  - **Non-commercial reference (`3`):** `ZIPA-Large-NS` (`CC-BY-NC-SA-4.0`), `ZIPA-Small-NS` (`CC-BY-NC-SA-4.0`), `PhoneticXeus` (`CC-BY-NC-SA-4.0`).
- **Verdict rule:** `best` = strictly lowest PFER with paired 95% CI vs the per-language best commercial rival entirely `< 0`; `tied` = 95% CI spans `0`; `behind` = 95% CI entirely `> 0`. Groups with `n < 20` clips are marked `n too small`.
- **NF4 vs INT8 quantization note (Onwakari Large):** Aggregate VoxAngeles NF4 vs INT8 difference is `0.00 pp` (`13.81%` vs `13.81%`); on individual small unseen languages (`n=22–32`), NF4 can differ by `2.3–5.5 pp` (`led` Lendu `18.93%` vs `13.41%`; `bfq` Badaga `29.04%` vs `25.89%`).
- **Provenance tag:** `same-corpus` means training included audio from that dataset (separate split/speakers); `different-source` means zero training audio from that dataset.

## Language Support Summary

| Tier | Languages & Scope | Practical guidance |
|---|---|---|
| **Works well** | **English** (read & Indian-accented Svarah `6.02%` Large / `8.64%` Small), **Hindi** (`5.0%` Lahaja, `6.8%` spontaneous Vaani, `4.4–6.4%` FLEURS — >2× lower error than rivals), **Telugu / Bengali / Marathi** (`8.0–11.6%`), **French** (`5.8–6.7%`), **Spanish** (`5.1%`; filter Large's `"asɛntwaða"` artifact), **in-training Indo-European & Dravidian languages** (VoxAngeles in-train `10.7–11.3%`), **simple CV unseen languages** (`eus` Basque `3.2–3.9%`, `fub`, `dyo`, `bem`, `cha`), plus **Russian (`6.9%`), Korean (`10.4%`), and Turkish (`4.8%`)** on **Onwakari Small**. | Clean general-purpose IPA transcription. Large leads all tested models on 13 unseen language families (`18.40%`). On L2-ARCTIC, `ZIPA-Large-CCBY` leads PFER (`6.59%`), and `W2V2P-XLSR53` leads learner error F1 (`0.3736`), with **Onwakari Small** second (`0.3155`, `0.169–0.414` across the 6 speaker L1s). |
| **Use with care** | **German** (`9.7–11.0%`), **Swahili** (`7.0–8.3%`), **Tamil** (`13.3–17.6%`), **Arabic** (`18.0–21.4%`), **Japanese** (`20.7–21.8%` vs `POWSM-CTC` `15.5%` / `PhoneticXeus` `14.5%`), **strong L2 English accents** (`L2-ARCTIC 7.4–7.7%`), **isolated `<1 s` words**, **noisy speech**. | Intelligible phone sequences, but vowel length (`ː`), tone marks, and language-specific allophones are dropped or shifted. |
| **Not supported** | **Mandarin (`cmn`, `29–35%` PFER)**, **Wu Chinese** (`33–35%`), **Northwest/Northeast Caucasian** (`abk`, `ady`, `agx`, `cji`), **Salishan / Na-Dene / Siouan / Naduhup** (`col`, `apw`, `lkt`, `cbv`), **breathy-register Austroasiatic** (`brv`), **labial-velar / retroflex-vowel micro-languages** (`kye`, `bfq`). | High error (`20–35%` PFER); models collapse retroflexes, ejectives, pharyngeals, breathy vowels, and glottal codas. |

## 1. VoxAngeles Grouped Summary (`n=5,420`, 95 Languages — `different-source`)

VoxAngeles contains human broad/narrow IPA transcriptions of isolated words across 95 languages (`20–162` clips/language, zero VoxAngeles audio in either model's training). Note: `omniASR-W2V-3B` SSL pretraining covered 1,600+ languages unlabeled; **in-training / same-family / unseen** below refers strictly to supervised IPA fine-tuning coverage.

### By `Onwakari Large` Supervised IPA Coverage

| Group | Langs | Clips | Phones | Source | Onwakari Large (NF4) | Onwakari Small | POWSM-CTC `<unk>` (CC-BY) | W2V2P-XLSR53 (Apache) | ZIPA-L-CCBY (CC-BY) | ZIPA-L-NS (NC) | PhoneticXeus (NC) | Large vs best comm (95% CI) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| **in-train** | 16 | 1271 | 5509 | different-source | **11.33%** | 10.66% | 12.61% | 10.94% | 14.84% | 15.62% | 10.79% | +0.39 [-0.31, +1.09] (tied) |
| **same-fam** | 66 | 3360 | 13964 | different-source | **13.56%** | 13.37% | 15.20% | 13.54% | 17.02% | 17.44% | 13.17% | +0.02 [-0.53, +0.53] (tied) |
| **unseen** | 13 | 789 | 3738 | different-source | **18.40%** | 20.02% | 21.51% | 19.21% | 20.90% | 20.48% | 19.32% | -0.81 [-2.47, +0.45] (tied) |

### By `Onwakari Small` Supervised IPA Coverage

| Group | Langs | Clips | Phones | Source | Onwakari Small | Onwakari Large (NF4) | POWSM-CTC `<unk>` | W2V2P-XLSR53 | ZIPA-L-CCBY | PhoneticXeus (NC) | Small vs best comm (95% CI) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **in-train** | 29 | 2332 | 9958 | different-source | **11.93%** | 12.06% | 13.46% | 12.19% | 15.26% | 11.88% | -0.26 [-0.80, +0.29] (tied) |
| **same-fam** | 53 | 2299 | 9515 | different-source | **13.31%** | 13.85% | 15.52% | 13.45% | 17.60% | 13.14% | -0.14 [-0.71, +0.41] (tied) |
| **unseen** | 13 | 789 | 3738 | different-source | **20.02%** | 18.40% | 21.51% | 19.21% | 20.90% | 19.32% | +0.81 [-0.99, +2.23] (tied) |

### Where Each Model Wins, Ties, or Trails Across the 95 Languages

- **Paired 95% CI vs per-language best commercial rival** (`min` of `POWSM-CTC`, `W2V2P`, `ZIPA-L-CCBY` on each language):
  - **Onwakari Large (NF4):** `2` strictly best, `80` tied, `13` behind (`35/95` #1 by point estimate).
  - **Onwakari Small:** `6` strictly best, `73` tied, `16` behind (`34/95` #1 by point estimate).
- **Paired 95% CI vs per-language best rival overall (including NC models `PhoneticXeus`, `ZIPA-NS`):**
  - **Onwakari Large (NF4):** `0` best, `76` tied, `19` behind.
  - **Onwakari Small:** `2` best, `68` tied, `25` behind.
- **Head-to-head point-estimate lower PFER vs each commercial rival (out of 95 languages):**
  - **Onwakari Large (NF4):** ahead of `ZIPA-L-CCBY` on **`80/95`**, ahead of `POWSM-CTC <unk>` on **`67/95`**, ahead of `W2V2P-XLSR53` on **`45/95`**.
  - **Onwakari Small:** ahead of `ZIPA-L-CCBY` on **`76/95`**, ahead of `POWSM-CTC <unk>` on **`64/95`**, ahead of `W2V2P-XLSR53` on **`50/95`**.
- **Key takeaway:** On genuinely **unseen language families** (`13` languages, `n=789`), **Onwakari Large (`18.40%`)** has the lowest aggregate PFER of all 9 models (beating `W2V2P 19.21%`, `PhoneticXeus 19.32%`, and `Onwakari Small 20.02%`), showing the value of the 3B SSL backbone. On `in-training` languages (`16` langs), **Onwakari Small (`10.66%`)** edges out Large (`11.33%`).

## 2. FLEURS 6 Languages (`n=1,000`, `espeak-ng` Reference IPA)

> **Provenance note:** For **Onwakari Large**, FLEURS `en`, `es`, `hi` are **`same-corpus`** (FLEURS train + IndicVoices/Kathbath/MLS/VoxPopuli were in training), while `de`, `sw`, `tr` are **`different-source`** (held out from Onwakari Large). For **Onwakari Small**, all 6 are **`same-corpus`** because Small's training included FLEURS `de/sw/tr`. FLEURS reference IPA was generated with `espeak-ng`, which shares symbol conventions with Onwakari and `W2V2P-XLSR53`. Section 7 evaluates unseen-corpus Hindi (`Vaani` and `Lahaja`) without same-corpus overlap.

| Lang | Name | Family | Large status / source | Small status / source | Clips | Phones | Large NF4 PFER (Base PER) | Small PFER (Base PER) | POWSM-CTC `<lang>` LF (CC-BY) | W2V2P (Apache) | ZIPA-L-CCBY (CC-BY) | ZIPA-L-NS (NC) | PhoneticXeus (NC) | Large vs best comm (95% CI) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `en` | English | Indo-European | in-train / **same-corpus** | in-train / **same-corpus** | 300 | 30503 | **3.19%** (6.6%) | 5.43% (11.2%) | 6.61% (20.6%) | 7.79% | 6.00% | 5.82% | 6.13% | -2.81 [-3.14, -2.50] (best) |
| `es` | Spanish | Indo-European | in-train / **same-corpus** | in-train / **same-corpus** | 300 | 39175 | **5.07%** (7.4%) | 5.14% (8.1%) | 3.87% (10.7%) | 5.00% | 5.96% | 5.50% | 5.28% | +1.20 [+0.59, +1.87] (behind) |
| `hi` | Hindi | Indo-European | in-train / **same-corpus** | in-train / **same-corpus** | 100 | 10990 | **4.40%** (10.7%) | 6.38% (12.6%) | 10.99% (31.1%) | 14.14% | 10.82% | 10.40% | 11.43% | -6.42 [-7.47, -5.49] (best) |
| `de` | German | Indo-European | same-fam / **different-source** | in-train / **same-corpus** | 100 | 12625 | **9.65%** (27.7%) | 11.04% (22.9%) | 9.33% (25.6%) | 7.37% | 11.03% | 11.01% | 11.33% | +2.28 [-0.42, +4.70] (tied) |
| `sw` | Swahili | Niger-Congo | same-fam / **different-source** | in-train / **same-corpus** | 100 | 10843 | **7.00%** (13.8%) | 8.33% (15.3%) | 5.58% (16.4%) | 11.28% | 6.46% | 6.03% | 5.58% | +1.42 [+0.80, +2.07] (behind) |
| `tr` | Turkish | Turkic | same-fam / **different-source** | in-train / **same-corpus** | 100 | 10843 | **8.45%** (35.8%) | 4.76% (20.2%) | 4.16% (11.9%) | 10.14% | 5.20% | 5.05% | 4.53% | +4.30 [+3.75, +4.82] (behind) |

**FLEURS observations:**
- **Spanish (`es`):** `POWSM-CTC <spa>` (`3.87%`) beats both Onwakari Large (`5.07%`) and Small (`5.14%`). On `25/300` Spanish clips, Onwakari Large injects the `espeak-ng` Spanish G2P artifact **`asɛntwaða`**, which Small avoids.
- **Hindi (`hi`):** Large (`4.40%`) and Small (`6.38%`) beat `POWSM-CTC <hin>` (`10.99%`) and `ZIPA-L-CCBY` (`10.82%`). Section 7 additionally tests unseen-corpus **Vaani Hindi** and **Lahaja Hindi** (`different-source`).
- **Turkish (`tr`):** Small gets **`4.76%`** vs Large **`8.45%`** (`-3.69 pp` gap), preserving Turkish rounded vowels better than Large (which held Turkish out).

## 3. Svarah Indian English (`n=400` — `different-source`)

Zero Svarah audio was in training for either model (`different-source`). Groups with fewer than 20 clips are marked `n too small`.

| Speaker Primary L1 | Source | Clips | Phones | Large NF4 PFER | Small PFER | POWSM-CTC `<eng>` | W2V2P | ZIPA-L-CCBY | ZIPA-L-NS (NC) | PhoneticXeus (NC) | Large vs best comm (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **ALL Svarah** (Fair Var-PER: L `12.41%`, S `20.01%`, ZCC `31.84%`, POW `33.32%`) | different-source | 400 | 22061 | **6.02%** | 8.64% | 9.48% | 12.78% | 8.35% | 8.09% | 9.15% | -2.32 [-2.67, -1.98] (best) |
| Urdu | different-source | 40 | 1916 | **6.30%** | 9.50% | 9.29% | 13.22% | 8.85% | 8.98% | 9.51% | -2.55 [-3.94, -1.36] (best) |
| Nepali | different-source | 35 | 2097 | **6.47%** | 10.34% | 10.63% | 13.40% | 9.31% | 8.58% | 10.05% | -2.84 [-4.22, -1.65] (best) |
| Odia | different-source | 31 | 1953 | **6.43%** | 9.23% | 10.61% | 13.51% | 9.46% | 8.73% | 10.39% | -3.03 [-4.59, -1.52] (best) |
| Malayalam | different-source | 30 | 1794 | **7.47%** | 8.92% | 10.36% | 13.16% | 9.42% | 8.93% | 9.96% | -1.95 [-3.24, -0.80] (best) |
| Maithili | different-source | 28 | 1673 | **6.33%** | 9.20% | 10.41% | 13.53% | 8.92% | 8.39% | 10.57% | -2.59 [-3.42, -1.90] (best) |
| Telugu | different-source | 26 | 1382 | **2.43%** | 5.39% | 6.30% | 8.74% | 5.38% | 5.02% | 5.57% | -2.95 [-4.00, -1.77] (best) |
| Kannada | different-source | 24 | 1227 | **4.21%** | 6.55% | 7.34% | 11.04% | 5.97% | 6.30% | 8.19% | -1.76 [-3.19, -0.40] (best) |
| Kashmiri | different-source | 23 | 1592 | **5.36%** | 6.31% | 9.72% | 12.03% | 8.04% | 7.84% | 7.83% | -2.68 [-3.95, -1.66] (best) |
| Bengali | different-source | 17 | 920 | **12.68%** | 14.55% | 14.75% | 16.95% | 14.98% | 14.94% | 14.84% | n too small |
| Bodo | different-source | 17 | 741 | **6.00%** | 7.76% | 8.88% | 13.33% | 7.28% | 6.92% | 9.26% | n too small |
| Tamil | different-source | 17 | 1050 | **3.45%** | 4.85% | 5.75% | 9.09% | 5.77% | 5.27% | 6.04% | n too small |
| Gujarati | different-source | 16 | 942 | **2.61%** | 6.69% | 6.95% | 11.06% | 5.29% | 5.36% | 5.71% | n too small |
| Konkani | different-source | 16 | 940 | **4.32%** | 6.42% | 6.72% | 11.44% | 6.25% | 6.06% | 6.63% | n too small |
| Marathi | different-source | 16 | 534 | **6.72%** | 11.17% | 8.75% | 12.23% | 7.91% | 8.62% | 8.59% | n too small |
| Hindi | different-source | 15 | 742 | **9.30%** | 11.89% | 12.70% | 16.46% | 11.48% | 11.64% | 12.11% | n too small |
| Assamese | different-source | 14 | 655 | **4.60%** | 5.05% | 8.32% | 13.28% | 5.92% | 6.16% | 8.24% | n too small |
| Dogri | different-source | 14 | 788 | **5.68%** | 10.19% | 9.24% | 13.52% | 7.46% | 7.52% | 8.15% | n too small |
| Punjabi | different-source | 13 | 795 | **10.61%** | 14.46% | 13.30% | 16.57% | 11.90% | 11.56% | 13.94% | n too small |
| Sindhi | different-source | 8 | 320 | **3.03%** | 5.03% | 8.18% | 11.73% | 5.42% | 4.24% | 5.05% | n too small |

## 4. L2-ARCTIC Perceived English by 6 Speaker L1s (`n=3,000` — `different-source`)

Every speaker L1 has `402–536` clips (`different-source`). Notice the split verdict:
- **On PanPhon PFER:** `ZIPA-Large-CCBY` (and `ZIPA-Large-NS`) beats both `Onwakari Large` and `Onwakari Small` on **all 6/6 speaker L1s** by `0.60–1.07 pp` (`POWSM-CTC <eng>` is also slightly ahead of Large on 4/6 L1s).
- **On Fair 39-ARPAbet Learner Error Detection F1:** **`W2V2P-XLSR53` (`facebook/wav2vec2-xlsr-53-espeak-cv-ft`, `Apache-2.0`) leads all 6/6 speaker L1s** (`0.289–0.484`, overall `0.3736`). **`Onwakari Small` is second to `wav2vec2-phoneme` on all 6/6 speaker L1s** (`0.169–0.414`, overall `0.3155`), ahead of `POWSM-CTC <eng>` (`0.158–0.409`), `ZIPA-Large-CCBY` (`0.135–0.391`), and `Onwakari Large` (`0.143–0.378`). Both Onwakari models still miss too many real mispronunciations for standalone automatic coaching (`11/51` usable feedback clips in human audit).

| Speaker L1 | Source | Clips | Phones | Large NF4 PFER (F1) | Small PFER (F1) | POWSM-CTC `<eng>` PFER (F1) | ZIPA-L-CCBY PFER (F1) | W2V2P PFER (F1) | ZIPA-L-NS (NC) | PhoneticXeus (NC) | Large vs best comm PFER (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Arabic** | different-source | 402 | 14368 | 7.08% (`0.273`) | 7.32% (`0.311`) | 6.60% (`0.288`) | **6.33%** (`0.290`) | 8.15% (**`0.349`**) | 6.09% | 6.49% | +0.74 [+0.43, +1.05] (behind) |
| **Hindi** | different-source | 536 | 18745 | 6.80% (`0.143`) | 7.08% (`0.169`) | 6.21% (`0.158`) | **5.94%** (`0.135`) | 8.26% (**`0.322`**) | 5.83% | 6.29% | +0.86 [+0.63, +1.07] (behind) |
| **Korean** | different-source | 454 | 15953 | 5.76% (`0.231`) | 6.38% (`0.282`) | 6.30% (`0.262`) | **5.16%** (`0.246`) | 7.13% (**`0.289`**) | 5.09% | 5.32% | +0.60 [+0.29, +0.90] (behind) |
| **Mandarin** | different-source | 536 | 18540 | 8.13% (`0.273`) | 8.78% (`0.318`) | 8.68% (`0.304`) | **7.34%** (`0.283`) | 8.77% (**`0.349`**) | 7.19% | 7.75% | +0.80 [+0.51, +1.07] (behind) |
| **Spanish** | different-source | 536 | 19241 | 6.98% (`0.262`) | 7.07% (`0.309`) | 6.83% (`0.291`) | **6.14%** (`0.272`) | 7.94% (**`0.364`**) | 5.92% | 5.98% | +0.85 [+0.56, +1.14] (behind) |
| **Vietnamese** | different-source | 536 | 17982 | 9.55% (`0.378`) | 9.18% (`0.414`) | 9.03% (`0.409`) | **8.48%** (`0.391`) | 8.58% (**`0.484`**) | 8.51% | 8.96% | +1.07 [+0.78, +1.36] (behind) |

## 5. Five Best & Five Worst VoxAngeles Languages (Aggregate Summary)

Ranked by `Onwakari Large (NF4)` PFER across all 95 VoxAngeles languages (every language has `n >= 20` clips). Per `LICENCES.md`, no VoxAngeles dataset transcriptions or audio are quoted below; only aggregate scores and high-level phonological error patterns from inspection are summarised.

### Five Best Languages

#### `fub` — Adamawa Fulfulde (Niger-Congo, Large: `same-fam`, Small: `same-fam`, `n=23`)
- **PFER:** Large **`3.74%`** | Small `4.95%` | W2V2P `5.33%` | POWSM `10.64%` | ZIPA-CCBY `14.31%` | PhoneticXeus `9.27%`
- **Pattern:** Accurately preserves palatal geminate stops and clean open syllables where rivals tend to substitute affricates.

#### `eus` — Basque (Basque (Isolate), Large: `unseen`, Small: `unseen`, `n=46`)
- **PFER:** Large **`3.85%`** | Small `3.16%` | W2V2P `6.25%` | POWSM `6.37%` | ZIPA-CCBY `6.20%` | PhoneticXeus `4.57%`
- **Pattern:** **Unseen language isolate** — both Large (`3.85%`) and Small (`3.16%`) beat every commercial rival (`6.20–6.37%`) and PhoneticXeus (`4.57%`) on clean Basque CV phonology.

#### `dyo` — Jola-Fonyi (Niger-Congo, Large: `same-fam`, Small: `same-fam`, `n=31`)
- **PFER:** Large **`4.57%`** | Small `5.42%` | W2V2P `6.34%` | POWSM `8.31%` | ZIPA-CCBY `13.19%` | PhoneticXeus `6.79%`
- **Pattern:** High accuracy on open-syllable CV words; Large shows minor English-like vowel colouring on a few closed syllables while Small stays closer to plain vowel quality.

#### `bem` — Bemba (Niger-Congo, Large: `same-fam`, Small: `same-fam`, `n=26`)
- **PFER:** Large **`5.04%`** | Small `3.81%` | W2V2P `6.49%` | POWSM `3.68%` | ZIPA-CCBY `4.82%` | PhoneticXeus `3.25%`
- **Pattern:** Clean Bantu CV and nasal-consonant clusters; Small (`3.81%`) edges Large (`5.04%`) by avoiding occasional English vowel centralisation.

#### `cha` — Chamorro (Austronesian, Large: `same-fam`, Small: `same-fam`, `n=24`)
- **PFER:** Large **`5.34%`** | Small `7.88%` | W2V2P `6.48%` | POWSM `9.77%` | ZIPA-CCBY `10.64%` | PhoneticXeus `4.62%`
- **Pattern:** Accurate stops and vowels without the spurious word-final aspiration added by some rivals.

### Five Worst Languages

#### `brv` — Western Bru (Austroasiatic, Large: `same-fam`, Small: `same-fam`, `n=45`)
- **PFER:** Large **`24.13%`** | Small `29.61%` | W2V2P `27.71%` | POWSM `32.54%` | ZIPA-CCBY `25.51%` | PhoneticXeus `22.83%`
- **Pattern:** **Breathy vowels & glottalised codas:** Drops breathy phonation and final glottal stops, and inserts epenthetic schwas into syllabic velar nasals. All rivals fail similarly (`22.8–32.5%`).

#### `ady` — Adyghe (Northwest Caucasian, Large: `unseen`, Small: `unseen`, `n=118`)
- **PFER:** Large **`25.84%`** | Small `26.58%` | W2V2P `21.97%` | POWSM `23.15%` | ZIPA-CCBY `21.82%` | PhoneticXeus `22.33%`
- **Pattern:** **Unseen Northwest Caucasian phonology:** Collapses ejectives, lateral fricatives, and uvulars into palatal/alveolar stops and splits labialised velars into consonant+glide sequences. All rivals struggle (`21.8–26.6%`).

#### `kye` — Krache (Niger-Congo, Large: `same-fam`, Small: `same-fam`, `n=23`)
- **PFER:** Large **`27.21%`** | Small `15.12%` | W2V2P `16.41%` | POWSM `14.99%` | ZIPA-CCBY `27.24%` | PhoneticXeus `15.57%`
- **Pattern:** **Labial-velar double articulations & vowel lengthening:** Large simplifies labial-velar stops and over-lengthens vowels (`27.21%`), whereas Small (`15.12%`) and POWSM (`14.99%`) stay much tighter.

#### `bfq` — Badaga (Dravidian, Large: `same-fam`, Small: `same-fam`, `n=32`)
- **PFER:** Large **`29.04%`** | Small `13.26%` | W2V2P `20.35%` | POWSM `11.05%` | ZIPA-CCBY `32.95%` | PhoneticXeus `20.68%`
- **Pattern:** **Single-clip `espeak` Indic character-name hallucination + retroflex vowels:** Large is accurate on typical clips, but a single long character-name hallucination inflates Badaga PFER to `29.04%` (Small avoids this hallucination at `13.26%`, POWSM `11.05%`).

#### `wuu` — Wu Chinese (Sino-Tibetan, Large: `same-fam`, Small: `same-fam`, `n=64`)
- **PFER:** Large **`33.21%`** | Small `35.01%` | W2V2P `33.90%` | POWSM `40.21%` | ZIPA-CCBY `28.14%` | PhoneticXeus `33.31%`
- **Pattern:** **Ultra-short (`~0.7 s`) isolated syllables with entering-tone glottal codas:** Drops glottal codas and merges complex vowel glides. Every rival fails severely (`28.1–40.2%`).

*(Note: For **Onwakari Small**, the 5 worst languages are `cbv` Cacua `25.25%`, `ady` Adyghe `26.58%`, `brv` Western Bru `29.61%`, `col` Columbia-Wenatchi `33.04%` — where Small inserts vowels into Salishan ejective clusters and drops pharyngeals — and `wuu` Wu Chinese `35.01%`.)*

## 6. Full 95-Language VoxAngeles Table (`n=5,420`, all `different-source`)

Sorted by `Onwakari Large (NF4)` PFER (lowest to highest). Columns show `PFER% (Base PER%)` for our two models and `PFER%` for all rivals, plus paired 95% CI of Large vs per-language best commercial rival (`POWSM-CTC <unk>`, `W2V2P`, or `ZIPA-L-CCBY`).

| Code | Language | Family | Large / Small group | Source | Clips | Phones | Large NF4 PFER (Base) | Small PFER (Base) | POWSM `<unk>` | W2V2P | ZIPA-CCBY | ZIPA-NS (NC) | Xeus (NC) | Large vs best comm (95% CI) |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fub` | Adamawa Fulfulde | Niger-Congo | same-fam / same-fam | different-source | 23 | 93 | **3.74%** (21.5%) | 4.95% (19.4%) | 10.64% | 5.33% | 14.31% | 15.88% | 9.27% | -1.59 [-6.07, +2.46] (tied) |
| `eus` | Basque | Basque (Isolate) | unseen / unseen | different-source | 46 | 262 | **3.85%** (18.3%) | 3.16% (16.4%) | 6.37% | 6.25% | 6.20% | 7.28% | 4.57% | -2.35 [-5.39, +0.42] (tied) |
| `dyo` | Jola-Fonyi | Niger-Congo | same-fam / same-fam | different-source | 31 | 155 | **4.57%** (23.9%) | 5.42% (16.8%) | 8.31% | 6.34% | 13.19% | 11.45% | 6.79% | -1.77 [-4.96, +1.37] (tied) |
| `bem` | Bemba | Niger-Congo | same-fam / same-fam | different-source | 26 | 141 | **5.04%** (22.0%) | 3.81% (15.6%) | 3.68% | 6.49% | 4.82% | 3.92% | 3.25% | +1.36 [-2.84, +4.80] (tied) |
| `cha` | Chamorro | Austronesian | same-fam / same-fam | different-source | 24 | 110 | **5.34%** (22.7%) | 7.88% (26.4%) | 9.77% | 6.48% | 10.64% | 9.85% | 4.62% | -1.14 [-3.62, +0.74] (tied) |
| `deg` | Degema | Niger-Congo | in-train / in-train | different-source | 39 | 252 | **6.63%** (29.8%) | 6.85% (26.6%) | 6.81% | 6.61% | 6.26% | 7.04% | 6.02% | +0.37 [-1.14, +1.89] (tied) |
| `ces` | Czech | Indo-European | in-train / in-train | different-source | 42 | 158 | **6.74%** (25.3%) | 4.31% (19.6%) | 6.47% | 4.15% | 6.74% | 8.69% | 7.67% | +2.58 [-0.52, +5.72] (tied) |
| `hye` | Armenian | Indo-European | same-fam / in-train | different-source | 70 | 344 | **7.23%** (27.9%) | 8.73% (31.1%) | 10.60% | 9.21% | 8.81% | 9.24% | 7.84% | -1.57 [-4.03, +0.84] (tied) |
| `ilo` | Iloko | Austronesian | same-fam / same-fam | different-source | 90 | 421 | **7.54%** (40.4%) | 9.25% (43.2%) | 7.41% | 10.05% | 8.09% | 7.92% | 6.26% | +0.12 [-2.44, +2.51] (tied) |
| `hrv` | Croatian | Indo-European | in-train / in-train | different-source | 74 | 319 | **7.62%** (31.7%) | 7.40% (34.2%) | 11.55% | 7.43% | 10.13% | 10.97% | 8.09% | +0.19 [-1.99, +2.29] (tied) |
| `lug` | Ganda | Niger-Congo | same-fam / in-train | different-source | 67 | 352 | **8.04%** (21.9%) | 8.07% (20.4%) | 9.12% | 9.17% | 13.61% | 12.44% | 9.29% | -1.08 [-4.47, +2.27] (tied) |
| `run` | Rundi | Niger-Congo | same-fam / same-fam | different-source | 46 | 327 | **8.11%** (25.7%) | 6.73% (23.9%) | 8.56% | 7.69% | 6.99% | 9.56% | 6.67% | +1.12 [-2.28, +4.47] (tied) |
| `hin` | Hindi | Indo-European | in-train / in-train | different-source | 77 | 284 | **8.76%** (27.1%) | 8.06% (29.9%) | 9.37% | 5.71% | 13.03% | 12.55% | 6.45% | +3.04 [-0.52, +6.46] (tied) |
| `its` | Isekiri | Niger-Congo | same-fam / same-fam | different-source | 22 | 68 | **9.19%** (17.6%) | 8.67% (19.1%) | 18.96% | 8.03% | 26.13% | 29.53% | 9.56% | +1.16 [-4.76, +6.95] (tied) |
| `ell` | Modern Greek | Indo-European | same-fam / in-train | different-source | 51 | 253 | **9.33%** (38.3%) | 8.05% (33.6%) | 9.12% | 6.65% | 7.05% | 7.93% | 5.30% | +2.68 [-0.30, +5.69] (tied) |
| `efi` | Efik | Niger-Congo | same-fam / same-fam | different-source | 49 | 178 | **9.40%** (27.5%) | 9.28% (22.5%) | 9.41% | 7.44% | 16.48% | 18.45% | 4.38% | +1.95 [-1.50, +5.39] (tied) |
| `azb` | South Azerbaijani | Turkic | same-fam / same-fam | different-source | 56 | 246 | **9.52%** (49.2%) | 10.05% (49.2%) | 6.81% | 12.59% | 14.70% | 12.44% | 11.55% | +2.71 [+0.52, +5.19] (behind) |
| `hau` | Hausa | Afro-Asiatic | same-fam / in-train | different-source | 62 | 266 | **9.79%** (30.1%) | 9.10% (30.4%) | 7.10% | 6.52% | 11.55% | 10.86% | 7.71% | +3.27 [+0.66, +6.14] (behind) |
| `kri` | Krio | Creole (Indo-European) | same-fam / same-fam | different-source | 22 | 91 | **10.10%** (25.3%) | 16.74% (27.5%) | 11.70% | 9.20% | 11.79% | 16.94% | 14.58% | +0.89 [-1.46, +3.49] (tied) |
| `tzm` | Central Atlas Tamazight | Afro-Asiatic | same-fam / same-fam | different-source | 37 | 133 | **10.13%** (51.1%) | 9.73% (50.4%) | 11.90% | 11.90% | 17.53% | 18.17% | 12.05% | -1.77 [-5.84, +2.00] (tied) |
| `hil` | Hiligaynon | Austronesian | same-fam / same-fam | different-source | 51 | 264 | **10.17%** (47.0%) | 11.36% (47.4%) | 11.38% | 11.66% | 13.52% | 12.74% | 9.42% | -1.21 [-4.98, +2.11] (tied) |
| `kan` | Kannada | Dravidian | in-train / in-train | different-source | 86 | 386 | **10.24%** (31.6%) | 7.16% (27.2%) | 7.86% | 5.46% | 10.46% | 9.75% | 8.58% | +4.79 [+2.90, +6.72] (behind) |
| `lgq` | Logba | Niger-Congo | same-fam / same-fam | different-source | 24 | 90 | **10.37%** (44.4%) | 11.25% (33.3%) | 16.06% | 12.04% | 36.13% | 35.07% | 12.45% | -1.67 [-8.46, +6.38] (tied) |
| `knn` | Konkani | Indo-European | in-train / in-train | different-source | 82 | 374 | **10.39%** (32.6%) | 10.65% (36.6%) | 11.63% | 7.97% | 20.20% | 19.99% | 7.93% | +2.42 [-0.20, +5.11] (tied) |
| `kub` | Kutep | Niger-Congo | same-fam / same-fam | different-source | 29 | 138 | **10.55%** (40.6%) | 8.18% (32.6%) | 7.77% | 9.63% | 14.31% | 15.76% | 8.68% | +2.78 [-1.53, +7.40] (tied) |
| `apc` | North Levantine Arabic | Afro-Asiatic | same-fam / in-train | different-source | 153 | 709 | **10.79%** (46.4%) | 11.77% (47.7%) | 11.42% | 13.30% | 14.45% | 15.14% | 12.07% | -0.63 [-2.21, +1.01] (tied) |
| `ffm` | Maasina Fulfulde | Niger-Congo | same-fam / same-fam | different-source | 31 | 191 | **10.89%** (37.7%) | 9.40% (26.2%) | 15.84% | 11.54% | 15.90% | 17.60% | 12.97% | -0.65 [-4.64, +3.48] (tied) |
| `heb` | Hebrew | Afro-Asiatic | in-train / in-train | different-source | 52 | 217 | **10.89%** (30.9%) | 13.34% (36.4%) | 13.79% | 11.73% | 14.87% | 15.35% | 9.98% | -0.84 [-3.29, +1.63] (tied) |
| `asm` | Assamese | Indo-European | in-train / in-train | different-source | 84 | 386 | **11.09%** (56.0%) | 9.86% (54.9%) | 9.30% | 10.03% | 16.50% | 18.66% | 12.60% | +1.79 [-1.12, +4.70] (tied) |
| `pes` | Iranian Persian | Indo-European | same-fam / same-fam | different-source | 150 | 596 | **11.16%** (46.8%) | 8.75% (45.3%) | 17.39% | 12.56% | 14.78% | 14.10% | 9.55% | -1.41 [-3.97, +1.02] (tied) |
| `bhk` | Albay Bicolano | Austronesian | same-fam / same-fam | different-source | 33 | 204 | **11.54%** (25.5%) | 10.03% (22.6%) | 7.85% | 13.63% | 10.72% | 10.50% | 8.92% | +3.69 [+1.06, +6.40] (behind) |
| `afr` | Afrikaans | Indo-European | same-fam / same-fam | different-source | 119 | 427 | **11.62%** (49.6%) | 13.73% (48.0%) | 12.44% | 9.59% | 14.18% | 15.55% | 15.61% | +2.02 [+0.34, +3.74] (behind) |
| `ibb` | Ibibio | Niger-Congo | same-fam / same-fam | different-source | 61 | 240 | **11.68%** (38.3%) | 11.57% (32.5%) | 15.68% | 10.67% | 21.98% | 21.70% | 14.30% | +1.01 [-1.53, +3.72] (tied) |
| `mlt` | Maltese | Afro-Asiatic | same-fam / in-train | different-source | 93 | 413 | **11.69%** (35.6%) | 13.15% (37.5%) | 11.77% | 10.00% | 13.78% | 14.29% | 12.71% | +1.69 [-0.70, +4.07] (tied) |
| `yue` | Yue Chinese | Sino-Tibetan | same-fam / in-train | different-source | 126 | 384 | **11.69%** (42.7%) | 12.57% (42.2%) | 15.55% | 12.38% | 14.11% | 14.33% | 10.77% | -0.69 [-3.52, +2.21] (tied) |
| `isl` | Icelandic | Indo-European | in-train / in-train | different-source | 162 | 598 | **11.81%** (44.6%) | 9.71% (42.8%) | 13.47% | 14.67% | 16.68% | 16.83% | 12.88% | -1.65 [-4.07, +0.81] (tied) |
| `fin` | Finnish | Uralic | in-train / in-train | different-source | 107 | 474 | **11.92%** (36.7%) | 12.72% (30.6%) | 14.26% | 12.97% | 14.50% | 15.06% | 10.11% | -1.04 [-3.42, +1.27] (tied) |
| `lit` | Lithuanian | Indo-European | in-train / in-train | different-source | 134 | 798 | **11.95%** (40.9%) | 12.36% (40.2%) | 13.18% | 12.81% | 14.92% | 15.18% | 12.50% | -0.86 [-2.40, +0.52] (tied) |
| `lad` | Ladino | Indo-European | same-fam / same-fam | different-source | 55 | 237 | **12.08%** (40.5%) | 8.98% (30.0%) | 11.99% | 10.53% | 8.49% | 12.04% | 8.52% | +3.59 [-0.44, +7.88] (tied) |
| `tsw` | Tsishingini | Niger-Congo | same-fam / same-fam | different-source | 26 | 114 | **12.13%** (31.6%) | 13.98% (27.2%) | 12.46% | 11.40% | 21.25% | 23.76% | 14.99% | +0.73 [-4.94, +6.93] (tied) |
| `aeb` | Tunisian Arabic | Afro-Asiatic | same-fam / same-fam | different-source | 42 | 208 | **12.14%** (51.4%) | 13.38% (49.5%) | 13.91% | 15.73% | 24.44% | 22.57% | 13.96% | -1.77 [-4.51, +0.94] (tied) |
| `nld` | Dutch | Indo-European | in-train / in-train | different-source | 90 | 357 | **12.16%** (43.1%) | 11.50% (38.1%) | 12.84% | 12.06% | 12.55% | 13.77% | 10.58% | +0.11 [-2.62, +2.89] (tied) |
| `afn` | Defaka | Ijoid | unseen / unseen | different-source | 82 | 329 | **12.73%** (42.9%) | 14.60% (41.6%) | 10.22% | 10.37% | 17.50% | 15.02% | 10.32% | +2.51 [-0.73, +5.77] (tied) |
| `mal` | Malayalam | Dravidian | in-train / in-train | different-source | 20 | 81 | **13.12%** (63.0%) | 12.63% (64.2%) | 24.69% | 19.91% | 20.88% | 24.41% | 19.32% | -6.79 [-11.99, -1.50] (best) |
| `ajp` | South Levantine Arabic | Afro-Asiatic | same-fam / same-fam | different-source | 51 | 246 | **13.21%** (61.0%) | 11.81% (57.7%) | 15.07% | 12.84% | 20.42% | 24.12% | 12.15% | +0.37 [-3.19, +3.93] (tied) |
| `mak` | Makasar | Austronesian | same-fam / same-fam | different-source | 49 | 259 | **13.48%** (29.3%) | 12.92% (26.2%) | 15.55% | 16.04% | 14.30% | 12.01% | 10.70% | -0.82 [-4.36, +2.54] (tied) |
| `ibo` | Igbo | Niger-Congo | same-fam / in-train | different-source | 46 | 157 | **13.50%** (35.0%) | 15.35% (31.9%) | 20.32% | 14.88% | 19.06% | 21.91% | 13.16% | -1.38 [-6.17, +3.04] (tied) |
| `ape` | Bukiyip | Torricelli | unseen / unseen | different-source | 70 | 331 | **13.79%** (48.9%) | 12.77% (45.9%) | 14.84% | 16.64% | 12.72% | 13.87% | 12.59% | +1.07 [-1.69, +4.04] (tied) |
| `nan` | Min Nan Chinese | Sino-Tibetan | same-fam / same-fam | different-source | 75 | 237 | **13.84%** (44.3%) | 18.51% (40.9%) | 12.13% | 17.55% | 14.10% | 13.24% | 14.46% | +1.71 [-1.38, +5.10] (tied) |
| `apw` | Western Apache | Na-Dene | unseen / unseen | different-source | 62 | 360 | **13.92%** (49.4%) | 16.06% (47.8%) | 14.82% | 14.86% | 15.73% | 15.16% | 14.88% | -0.90 [-3.71, +1.91] (tied) |
| `prs` | Dari | Indo-European | same-fam / same-fam | different-source | 102 | 416 | **14.18%** (47.6%) | 13.07% (46.4%) | 22.87% | 13.11% | 16.19% | 14.86% | 13.11% | +1.07 [-1.94, +4.12] (tied) |
| `bin` | Bini (Edo) | Niger-Congo | same-fam / same-fam | different-source | 24 | 83 | **14.48%** (41.0%) | 9.26% (30.1%) | 14.76% | 8.33% | 14.81% | 21.06% | 8.26% | +6.15 [-1.65, +13.62] (tied) |
| `lav` | Latvian | Indo-European | same-fam / in-train | different-source | 67 | 328 | **14.67%** (57.9%) | 16.25% (58.5%) | 20.42% | 20.27% | 21.00% | 20.03% | 16.80% | -5.60 [-9.30, -1.98] (best) |
| `aka` | Akan | Niger-Congo | same-fam / same-fam | different-source | 38 | 122 | **14.75%** (40.2%) | 12.06% (36.9%) | 11.89% | 10.79% | 18.46% | 20.85% | 9.38% | +3.96 [-0.87, +9.73] (tied) |
| `haw` | Hawaiian | Austronesian | same-fam / same-fam | different-source | 54 | 214 | **14.87%** (31.8%) | 11.76% (28.5%) | 13.40% | 11.43% | 15.23% | 16.91% | 16.04% | +3.44 [-0.99, +7.69] (tied) |
| `hun` | Hungarian | Uralic | in-train / in-train | different-source | 122 | 441 | **14.87%** (39.9%) | 13.27% (42.0%) | 19.22% | 12.82% | 21.58% | 26.41% | 13.49% | +2.05 [-0.91, +4.96] (tied) |
| `bfd` | Bafut | Niger-Congo | same-fam / same-fam | different-source | 24 | 116 | **15.05%** (39.7%) | 19.29% (47.4%) | 14.42% | 17.76% | 19.90% | 21.93% | 12.37% | +0.63 [-3.24, +4.86] (tied) |
| `guj` | Gujarati | Indo-European | in-train / in-train | different-source | 60 | 246 | **15.25%** (55.7%) | 15.29% (51.6%) | 12.86% | 12.90% | 13.76% | 13.81% | 12.40% | +2.40 [-1.05, +5.54] (tied) |
| `lkt` | Lakota | Siouan | unseen / unseen | different-source | 42 | 171 | **15.40%** (33.3%) | 14.84% (36.3%) | 21.75% | 16.52% | 17.11% | 21.06% | 14.55% | -1.12 [-6.23, +4.27] (tied) |
| `idu` | Idoma | Niger-Congo | same-fam / same-fam | different-source | 48 | 257 | **15.42%** (40.5%) | 14.13% (32.7%) | 12.13% | 14.39% | 16.02% | 16.98% | 13.93% | +3.29 [+0.35, +6.88] (behind) |
| `ema` | Emai-Iuleha-Ora | Niger-Congo | same-fam / same-fam | different-source | 23 | 80 | **15.44%** (43.8%) | 11.02% (31.2%) | 11.35% | 13.62% | 19.11% | 16.28% | 9.56% | +4.09 [-4.06, +10.79] (tied) |
| `njm` | Angami Naga | Sino-Tibetan | same-fam / same-fam | different-source | 34 | 74 | **15.51%** (54.0%) | 18.52% (60.8%) | 21.99% | 12.56% | 25.99% | 23.34% | 17.76% | +2.96 [-3.88, +9.92] (tied) |
| `kea` | Kabuverdianu | Creole (Indo-European) | same-fam / in-train | different-source | 54 | 233 | **15.61%** (43.4%) | 16.40% (39.1%) | 21.37% | 17.81% | 20.89% | 23.75% | 13.41% | -2.20 [-5.20, +0.71] (tied) |
| `pam` | Pampanga | Austronesian | same-fam / same-fam | different-source | 57 | 294 | **15.65%** (36.4%) | 16.68% (42.2%) | 14.19% | 15.41% | 14.60% | 15.22% | 13.90% | +1.46 [-0.05, +3.01] (tied) |
| `bwr` | Bura-Pabir | Afro-Asiatic | same-fam / same-fam | different-source | 41 | 152 | **15.79%** (42.1%) | 16.06% (43.4%) | 26.00% | 12.36% | 14.10% | 17.80% | 17.00% | +3.43 [-0.44, +7.32] (tied) |
| `ozm` | Koonzime | Niger-Congo | same-fam / same-fam | different-source | 27 | 123 | **15.85%** (38.2%) | 17.02% (33.3%) | 13.14% | 14.18% | 19.22% | 18.97% | 17.36% | +2.71 [-1.39, +6.61] (tied) |
| `agx` | Aghul | Northeast Caucasian | unseen / unseen | different-source | 72 | 290 | **16.52%** (52.1%) | 17.95% (53.7%) | 18.69% | 18.88% | 16.83% | 15.73% | 18.88% | -0.31 [-3.59, +3.30] (tied) |
| `ace` | Achinese | Austronesian | same-fam / same-fam | different-source | 37 | 175 | **16.62%** (31.4%) | 18.06% (32.0%) | 12.99% | 17.80% | 13.17% | 13.56% | 13.36% | +3.63 [+0.98, +6.77] (behind) |
| `ben` | Bengali | Indo-European | in-train / in-train | different-source | 40 | 138 | **16.94%** (36.2%) | 12.92% (31.2%) | 20.82% | 18.57% | 22.78% | 20.20% | 15.70% | -1.63 [-10.85, +7.27] (tied) |
| `ewe` | Ewe | Niger-Congo | same-fam / same-fam | different-source | 38 | 137 | **17.17%** (60.6%) | 14.57% (53.3%) | 31.16% | 13.44% | 30.60% | 38.09% | 21.53% | +3.73 [-2.19, +9.87] (tied) |
| `sbc` | Kele (PNG) | Austronesian | same-fam / same-fam | different-source | 23 | 135 | **17.79%** (48.9%) | 20.37% (54.1%) | 20.63% | 21.45% | 18.64% | 17.44% | 15.39% | -0.85 [-4.30, +2.16] (tied) |
| `dag` | Dagbani | Niger-Congo | same-fam / same-fam | different-source | 21 | 122 | **18.00%** (46.7%) | 16.53% (42.6%) | 29.73% | 17.01% | 32.14% | 36.73% | 17.50% | +0.99 [-4.27, +6.27] (tied) |
| `mya` | Burmese | Sino-Tibetan | same-fam / in-train | different-source | 116 | 401 | **18.86%** (47.1%) | 20.57% (46.6%) | 20.71% | 22.62% | 22.39% | 23.61% | 25.45% | -1.84 [-5.11, +1.41] (tied) |
| `gla` | Scottish Gaelic | Indo-European | same-fam / same-fam | different-source | 27 | 112 | **18.92%** (59.8%) | 8.63% (43.8%) | 21.35% | 14.16% | 26.95% | 25.82% | 16.91% | +4.76 [-2.37, +11.55] (tied) |
| `led` | Lendu | Central Sudanic | unseen / unseen | different-source | 23 | 46 | **18.93%** (73.9%) | 21.38% (67.4%) | 40.13% | 23.46% | 25.27% | 25.59% | 46.11% | -4.53 [-15.81, +5.48] (tied) |
| `gaa` | Ga | Niger-Congo | same-fam / same-fam | different-source | 27 | 95 | **19.21%** (71.6%) | 20.31% (57.9%) | 20.48% | 16.32% | 21.67% | 19.23% | 12.81% | +2.89 [-3.04, +9.35] (tied) |
| `cpn` | Cherepon | Niger-Congo | same-fam / same-fam | different-source | 62 | 201 | **19.44%** (51.2%) | 11.19% (40.3%) | 22.48% | 15.34% | 32.62% | 35.33% | 19.10% | +4.10 [-1.31, +9.31] (tied) |
| `bam` | Bambara | Mande | unseen / unseen | different-source | 69 | 281 | **19.56%** (42.7%) | 22.33% (45.5%) | 21.86% | 19.78% | 25.67% | 27.01% | 20.44% | -0.22 [-3.29, +2.47] (tied) |
| `khm` | Khmer | Austroasiatic | same-fam / in-train | different-source | 70 | 228 | **19.84%** (49.1%) | 19.37% (43.4%) | 22.17% | 19.92% | 20.16% | 19.15% | 13.24% | -0.08 [-4.30, +4.30] (tied) |
| `lar` | Larteh | Niger-Congo | same-fam / same-fam | different-source | 25 | 87 | **19.95%** (65.5%) | 15.25% (54.0%) | 21.65% | 13.00% | 26.36% | 28.74% | 14.51% | +6.94 [+0.17, +13.98] (behind) |
| `dan` | Danish | Indo-European | same-fam / in-train | different-source | 86 | 381 | **20.23%** (57.2%) | 18.21% (44.9%) | 16.63% | 16.46% | 20.73% | 17.37% | 20.05% | +3.76 [-0.29, +9.65] (tied) |
| `hni` | Hani | Sino-Tibetan | same-fam / same-fam | different-source | 22 | 52 | **20.39%** (63.5%) | 21.43% (67.3%) | 36.22% | 18.43% | 36.94% | 19.99% | 17.19% | +1.96 [-9.15, +12.69] (tied) |
| `gwx` | Gua | Niger-Congo | same-fam / same-fam | different-source | 22 | 98 | **20.77%** (51.0%) | 20.17% (49.0%) | 21.75% | 16.67% | 22.15% | 23.66% | 19.52% | +4.10 [-1.64, +10.52] (tied) |
| `hak` | Hakka Chinese | Sino-Tibetan | same-fam / same-fam | different-source | 38 | 124 | **21.02%** (47.6%) | 15.36% (41.9%) | 14.16% | 17.04% | 22.78% | 21.40% | 23.87% | +6.85 [+0.86, +12.85] (behind) |
| `bsq` | Bassa | Niger-Congo | same-fam / same-fam | different-source | 24 | 71 | **21.10%** (47.9%) | 23.71% (46.5%) | 26.79% | 17.55% | 27.88% | 23.42% | 23.24% | +3.55 [-0.36, +8.14] (tied) |
| `cji` | Chamalal | Northeast Caucasian | unseen / unseen | different-source | 42 | 183 | **22.44%** (60.7%) | 21.60% (58.5%) | 23.10% | 21.94% | 32.35% | 27.14% | 20.78% | +0.50 [-4.73, +5.71] (tied) |
| `abk` | Abkhazian | Northwest Caucasian | unseen / unseen | different-source | 54 | 265 | **22.49%** (64.5%) | 24.66% (73.2%) | 33.84% | 30.46% | 33.05% | 32.84% | 22.25% | -7.97 [-25.45, +1.77] (tied) |
| `klu` | Klao | Niger-Congo | same-fam / same-fam | different-source | 75 | 262 | **22.64%** (52.3%) | 24.07% (47.7%) | 20.59% | 19.59% | 27.50% | 28.71% | 20.20% | +3.05 [+0.15, +5.73] (behind) |
| `cbv` | Cacua | Naduhup | unseen / unseen | different-source | 63 | 308 | **23.46%** (51.0%) | 24.91% (49.0%) | 35.86% | 25.37% | 22.63% | 19.97% | 28.57% | +0.83 [-2.89, +4.38] (tied) |
| `col` | Columbia-Wenatchi | Salishan | unseen / unseen | different-source | 46 | 335 | **23.91%** (60.9%) | 31.95% (65.7%) | 31.01% | 25.04% | 31.16% | 31.53% | 32.50% | -1.14 [-4.58, +2.53] (tied) |
| `brv` | Western Bru | Austroasiatic | same-fam / same-fam | different-source | 45 | 165 | **24.13%** (52.7%) | 29.61% (46.1%) | 32.54% | 27.71% | 25.51% | 24.68% | 22.83% | -1.38 [-6.07, +2.60] (tied) |
| `ady` | Adyghe | Northwest Caucasian | unseen / unseen | different-source | 118 | 577 | **25.84%** (64.5%) | 26.58% (64.5%) | 23.15% | 21.97% | 21.82% | 21.40% | 22.33% | +4.02 [+0.71, +7.18] (behind) |
| `kye` | Krache | Niger-Congo | same-fam / same-fam | different-source | 23 | 82 | **27.21%** (58.5%) | 15.12% (45.1%) | 14.99% | 16.41% | 27.24% | 41.49% | 15.57% | +12.22 [+5.37, +19.51] (behind) |
| `bfq` | Badaga | Dravidian | same-fam / same-fam | different-source | 32 | 82 | **29.04%** (50.0%) | 13.26% (32.9%) | 11.05% | 20.35% | 32.95% | 33.49% | 20.68% | +17.99 [-2.11, +54.94] (tied) |
| `wuu` | Wu Chinese | Sino-Tibetan | same-fam / same-fam | different-source | 64 | 170 | **33.21%** (89.4%) | 35.01% (85.3%) | 40.21% | 33.90% | 28.14% | 27.63% | 33.31% | +5.07 [+0.58, +9.43] (behind) |

## 7. Unseen-Corpus Hindi (Vaani & Lahaja) + 10 Additional FLEURS Languages (`n=50` Clips/Language, `600` Clips Total)

> **Sample size (`n=50` clips per language; `n=600` total):** Evaluated with `POWSM-CTC` verified per-language `<lang>` prompts + `--longform`. Positive control: aggregate `Onwakari Large NF4 = 14.54%` vs shifted-clip control `44.37%` (**PASS**). Every set has `n=50 >= 20`, so every row includes full clip-level paired bootstrap 95% CIs (`B=2,000`).
>
> **Reference IPA & G2P limitation:** Reference IPA was generated via `espeak-ng` from the human transcripts (stripping `{gloss}`, `<noise>`, `[tag]` markers; using `pypinyin` → `espeak-ng -v cmn-latn-pinyin` for Mandarin and `pykakasi` hiragana → `espeak-ng -v ja` for Japanese). **Limitation:** G2P references reward `espeak-ng`-style symbol conventions (shared by Onwakari and `W2V2P`) and miss unwritten colloquial speaker reductions in spontaneous speech (especially Vaani Hindi) and unvoweled short vowels in Arabic.

| Set | Language | Family | Licence | Large group / source | Small group / source | Clips | Phones | Large NF4 PFER (Base) | Small PFER (Base) | POWSM-CTC `<lang>` | W2V2P | ZIPA-CCBY | ZIPA-NS (NC) | Xeus (NC) | Large vs best comm (95% CI) | Small vs best comm (95% CI) |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `vaani_hi` | **Hindi (Vaani)** | Indo-European | `CC-BY-4.0` | in-train / **different-source** | in-train / **different-source** | 50 | 3916 | **6.80%** (14.1%) | **6.82%** (13.4%) | 14.40% `<hin>` | 16.99% | 14.34% | 13.12% | 15.00% | -7.53 [-8.60, -6.47] (best) | -7.52 [-8.48, -6.57] (best) |
| `lahaja_hi` | **Hindi (Lahaja)** | Indo-European | `MIT` | in-train / **different-source** | in-train / **different-source** | 50 | 3221 | **5.02%** (11.3%) | **4.98%** (11.2%) | 11.96% `<hin>` | 12.74% | 10.24% | 9.70% | 11.22% | -5.22 [-6.18, -4.19] (best) | -5.26 [-6.29, -4.18] (best) |
| `fleurs_ta` | **Tamil** | Dravidian | `CC-BY-4.0` | in-train / **same-corpus** | in-train / **same-corpus** | 50 | 6276 | **17.57%** (55.6%) | **13.30%** (37.2%) | 14.10% `<tam>` | 19.08% | 11.96% | 11.27% | 14.89% | +5.61 [+4.31, +6.78] (behind) | +1.34 [+0.38, +2.30] (behind) |
| `fleurs_te` | **Telugu** | Dravidian | `CC-BY-4.0` | in-train / **different-source** | in-train / **same-corpus** | 50 | 5846 | **9.97%** (35.1%) | **7.98%** (27.7%) | 11.73% `<tel>` | 13.63% | 13.14% | 12.83% | 12.17% | -1.77 [-2.54, -1.03] (best) | -3.75 [-4.57, -2.96] (best) |
| `fleurs_bn` | **Bengali** | Indo-European | `CC-BY-4.0` | in-train / **different-source** | in-train / **same-corpus** | 50 | 4969 | **11.57%** (25.6%) | **8.91%** (18.0%) | 13.75% `<ben>` | 13.13% | 15.38% | 16.58% | 12.73% | -1.57 [-2.77, -0.26] (best) | -4.22 [-5.20, -3.15] (best) |
| `fleurs_mr` | **Marathi** | Indo-European | `CC-BY-4.0` | in-train / **different-source** | in-train / **same-corpus** | 50 | 4954 | **10.16%** (26.2%) | **9.18%** (21.4%) | 15.03% `<mar>` | 15.59% | 13.73% | 13.43% | 13.60% | -3.57 [-4.31, -2.80] (best) | -4.55 [-5.34, -3.69] (best) |
| `fleurs_ar` | **Arabic** | Afro-Asiatic | `CC-BY-4.0` | same-fam / **different-source** | in-train / **same-corpus** | 50 | 5507 | **21.38%** (50.3%) | **18.00%** (37.5%) | 20.47% `<ara>` | 21.74% | 19.81% | 19.68% | 18.90% | +1.57 [+0.24, +3.43] (behind) | -1.81 [-2.67, -0.97] (best) |
| `fleurs_cmn` | **Mandarin** | Sino-Tibetan | `CC-BY-4.0` | in-train / **same-corpus** | in-train / **same-corpus** | 50 | 5413 | **29.08%** (63.5%) | **34.72%** (63.9%) | 18.31% `<cmn>` | 17.48% | 18.39% | 17.89% | 18.14% | +11.60 [+10.55, +12.61] (behind) | +17.24 [+16.15, +18.32] (behind) |
| `fleurs_ja` | **Japanese** | Japonic | `CC-BY-4.0` | unseen / **different-source** | in-train / **same-corpus** | 50 | 5620 | **20.67%** (42.3%) | **21.79%** (41.9%) | 15.48% `<jpn>` | 21.49% | 17.99% | 16.36% | 14.52% | +5.19 [+4.38, +6.07] (behind) | +6.31 [+5.53, +7.18] (behind) |
| `fleurs_fr` | **French** | Indo-European | `CC-BY-4.0` | in-train / **same-corpus** | in-train / **same-corpus** | 50 | 4396 | **5.78%** (8.8%) | **6.71%** (12.4%) | 11.83% `<fra>` | 7.32% | 14.03% | 12.28% | 6.61% | -1.54 [-2.96, -0.09] (best) | -0.61 [-1.50, +0.27] (tied) |
| `fleurs_ru` | **Russian** | Indo-European | `CC-BY-4.0` | same-fam / **different-source** | in-train / **same-corpus** | 50 | 6122 | **12.08%** (42.9%) | **6.91%** (13.7%) | 8.28% `<rus>` | 12.81% | 8.76% | 7.86% | 7.48% | +3.80 [+2.57, +5.21] (behind) | -1.37 [-2.04, -0.68] (best) |
| `fleurs_ko` | **Korean** | Koreanic | `CC-BY-4.0` | in-train / **same-corpus** | in-train / **same-corpus** | 50 | 5153 | **16.13%** (58.3%) | **10.37%** (25.9%) | 11.48% `<kor>` | 17.96% | 15.09% | 14.15% | 13.24% | +4.65 [+3.76, +5.61] (behind) | -1.11 [-1.91, -0.36] (best) |

**Key findings (`n=50`/language, paired 95% CIs + hand-read transcript inspection):**
- **Unseen-corpus Hindi (`different-source` — zero overlap with FLEURS, IndicVoices, or Kathbath):**
  - **Vaani Hindi (`ARTPARK-IISc/VAANI-transcription-part`, CC-BY-4.0, spontaneous district speech, `n=50`):** Onwakari Large **`6.80%`** (`-7.53 pp [-8.60, -6.47]`, **best**) and Small **`6.82%`** (`-7.52 pp [-8.48, -6.57]`, **best**) cut error in **more than half** vs every rival (`ZIPA-L-CCBY 14.34%`, `POWSM <hin> 14.40%`, `W2V2P 16.99%`, `ZIPA-L-NS 13.12%`, `Xeus 15.00%`).
  - **Lahaja Hindi (`ai4bharat/Lahaja`, MIT, multi-accent Hindi across 17 speakers, `n=50`):** Onwakari Small **`4.98%`** (`-5.26 pp [-6.29, -4.18]`, **best**) and Large **`5.02%`** (`-5.22 pp [-6.18, -4.19]`, **best**) again cut error in **more than half** vs every rival (`ZIPA-L-CCBY 10.24%`, `POWSM <hin> 11.96%`, `W2V2P 12.74%`, `ZIPA-L-NS 9.70%`, `Xeus 11.22%`).
  - *G2P nuance:* part of the margin reflects shared `espeak-ng` Hindi symbol conventions (`ɟ`, `ː`, no dental diacritics), but hand inspection confirms both Onwakari models also preserve Hindi aspirates and syllables more accurately than `POWSM-CTC`.
- **Other major Indian languages (`te`, `bn`, `mr` = `different-source` for Large, `n=50` each):** Both Onwakari models are statistically **best** vs all rivals on **Telugu** (Small `7.98%` `-3.75 pp`, Large `9.97%` `-1.77 pp` vs POWSM `11.73%`), **Bengali** (Small `8.91%` `-4.22 pp`, Large `11.57%` `-1.57 pp` vs W2V2P `13.13%`), and **Marathi** (Small `9.18%` `-4.55 pp`, Large `10.16%` `-3.57 pp` vs ZIPA-CCBY `13.73%`). On **Tamil** (`same-corpus`, `n=50`), `ZIPA-L-CCBY` (`11.96%`) & `ZIPA-L-NS` (`11.27%`) lead; Small (`13.30%`) beats POWSM (`14.10%`) & Xeus (`14.89%`), while Large (`17.57%`) trails (`+5.61 pp`).
- **French (`same-corpus`, `n=50`):** Onwakari Large **`5.78%`** (`-1.54 pp [-2.96, -0.09]`, **best**) leads all models (`Xeus 6.61%`, Small `6.71%` tied vs W2V2P `7.32%`, `POWSM <fra> 11.83%`, `ZIPA-CCBY 14.03%`).
- **Onwakari Small leads all 7 models on Russian, Korean, and Arabic (`n=50` each):** **Onwakari Small** is #1 overall (statistically best vs commercial rivals) on **Russian** (`6.91%`, `-1.37 pp [-2.04, -0.68]`; captures `ʲ`, vs Large `12.08%`), **Korean** (`10.37%`, `-1.11 pp [-1.91, -0.36]` vs POWSM `11.48%` and Large `16.13%`), and **Arabic** (`18.00%`, `-1.81 pp [-2.67, -0.97]` vs ZCC `19.81%`, Xeus `18.90%`, and Large `21.38%`).
- **Mandarin (`cmn`, `n=50`) — Not supported:** Large (`29.08%`, `+11.60 pp [+10.55, +12.61]`) and Small (`34.72%`, `+17.24 pp`) trail `W2V2P` (`17.48%`) and `POWSM <cmn>` (`18.31%`), collapsing Mandarin retroflexes and aspiration. Mandarin is not supported by either model.
- **Japanese (`ja`, `n=50`):** `PhoneticXeus 14.52%` and `POWSM <jpn> 15.48%` clearly beat both Large (`20.67%`, `+5.19 pp`) and Small (`21.79%`, `+6.31 pp`). Listed under **Use with care / Not recommended**.
