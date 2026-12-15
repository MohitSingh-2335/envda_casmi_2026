# Three-Stage Hybrid Benchmark & Ablation Report

## Problem & Motivation
Predicting 2D molecular structures from LC-MS/MS spectra under **MRR@25** (tautomer-canonicalized **InChIKey14**) spans three distinct novelty classes in `Enveda CASMI 2026`: compounds in public spectral libraries (`Class 1`), known structures in `COCONUT` or `PubChem` lacking public spectra (`Class 2`), and novel structures requiring de novo generation (`Class 3`). The starter tutorial notebook trains a single 102M-parameter BPE decoder for 1 epoch without adduct/mass conditioning and emits repetitive invalid SMILES (`NNN`, `SSSSSSSS...`).

## Leak-Free Evaluation Setup
- **Sample Test Exclusion:** `test.parquet` (`1,213` spectra) overlaps `1211/1211` `(adduct, precursor_mz, num_peaks)` signatures with `train.parquet`, so it is used only for format/runtime checks.
- **`Val-Class1` (`125` molecules, `597` spectra):** Half of `enveda-np-examples` (`timsTOF` spectra held out) matched against the rest of `train.parquet`, testing real cross-instrument library transfer.
- **`Val-Class2` (`236` molecules) & `Val-Class3` (`264` molecules):** `500` held-out natural products (`125` `enveda-np-examples` + `375` `riken`/`gnps`/`massbank`/`pluskal_ms2`, `2,468` spectra total) with **all** `33,056` matching spectra excluded from training and Stage 1 indexing.
  - `236` molecules naturally appear in external `COCONUT Dec 2026` + `PubChemLite 20261127` (`Val-Class2`).
  - `264` molecules lie outside those external databases (`Val-Class3`).

## Observed Results (Before vs After)

| Stage / Variant | Val-Class1 MRR@25 | Val-Class2 MRR@25 | Val-Class3 MRR@25 | Key Finding |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1 Only** (`tol=25 ppm`, precursor removed) | `0.9460` (`92.0%` Top-1, `99.2%` Top-25) | `0.0000` | `0.0000` | Removing `+-1.5 Da` precursor peak + matched-peak penalty reduces false-positive isomer cosine scores (`0.509 -> 0.305` median). |
| **Stage 2A Baseline** (`SpectrumFPNet`, default weights) | — | `0.3731` (`23.73%` Top-1, `84.75%` Top-25) | `0.0000` | Strong recall inside `+-25 ppm` across `1,076,680` structures, limited by unweighted Tanimoto/CLIP scoring. |
| **Stage 2A Tuned Scoring** (`CLIP 0.90 + Tan 0.40 + Bern 0.025`) | `0.4530` (`88.8%` Top-25) | `0.4368` (`29.24%` Top-1, `86.86%` Top-25) | `0.0000` | Contrastive CLIP similarity sharply separates same-mass structural isomers (`0.4197` even with `0.0` COCONUT bonus). |
| **Stage 2B Only** (`DreaMSFPHead`, 80k embeddings) | — | `0.3259` (`19.07%` Top-1, `80.08%` Top-25) | `0.0000` | Self-supervised MassIVE pretraining adds complementary structural signal in 9.5 min total GPU time. |
| **Stage 2A + 2B Ensemble** (`0.80 FPNet + 0.20 DreaMS`) | **`0.4611`** (`91.2%` Top-25) | **`0.4521`** (`30.93%` Top-1, `87.29%` Top-25) | `0.0000` | Ensembling two distinct model families gains `+0.0153` MRR@25 over `SpectrumFPNet` alone. |
| **Stage 3 Only** (`DeNovo` + Stage 2 FP/CLIP rerank) | — | — | **`0.0890`** (`8.33%` Top-1, `9.85%` Top-25) | `17.13M`-param regex SMILES Transformer (`vocab=47`) recovers exact novel molecules de novo (`0.0689` across all 500 `Val-Class23`). |
| **Final 4-Model Blend** (`0.40*C1 + 0.40*C2 + 0.20*C3`) | **`0.9449`** | **`0.3887`** | **`0.0456`** | Overall weighted CV MRR@25 = **`0.5426`** (`s1_high=0.78`, `s1_mid=0.60`, `s1_top_k=1`, `s1_bonus=0.10`, `s3_offset=-0.04`). |

## Verification & Known Limitations
- **Verification:** `pytest` passes all unit tests (`18 passed`), offline Kaggle CPU dry-run (`Kernel v4`, `Internet disabled`, 4-model bundle) completed in `486.3s` (`RDKit 2026.03.3`, `400` rows validated), official Kaggle competition submission `59858965` completed (`Public MRR@25: 0.215`, `Private MRR@25: 0.227`), and full CV results are stored in `data/processed/full_cv_report.json`.
- **Known Limitations:**
  1. `Class 2` analog false positives in `train.parquet` occasionally score `>= 0.60` on Stage 1 spectral similarity, reducing blended `Class 2` MRR@25 from `0.4521` standalone to `0.3887`.
  2. `COCONUT + PubChemLite` covers `47.2%` of held-out `Val-Class23`; molecules only in full `115M`-compound PubChem fall back to Stage 3 de novo generation.
  3. On pure Kaggle CPU inference, Stage 3 runs `1` spectrum x `12` samples per molecule and skips high-confidence Stage 1 hits (`>= 0.78`) to keep total offline runtime fast.
