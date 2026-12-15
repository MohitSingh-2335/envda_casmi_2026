# Enveda CASMI 2026 — Hybrid MS/MS Molecule Identification

Predicts up to 25 ranked 2D SMILES per molecule from LC-MS/MS spectra for the [Enveda CASMI 2026](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra) challenge, evaluated on **MRR@25** using RDKit `2026.03.3` tautomer-canonicalized **InChIKey14**.

Rather than relying on a single de novo decoder (the starter notebook fails with invalid/repetitive strings like `NNN` and `SSSSSSSS...`), this pipeline mirrors the three competition novelty classes using four complementary models.

## Architecture

```mermaid
flowchart LR
    Q["Query Spectra (1-16 per molecule_id)"] --> A["Adduct -> Neutral Mass (10 adducts)"]
    A --> S1["Stage 1: Spectral Library Match (train.parquet, +-25 ppm)"]
    A --> S2A["Stage 2A: SpectrumFPNet (Morgan-2048 + MACCS + CLIP)"]
    A --> S2B["Stage 2B: DreaMS Backbone + Residual Head"]
    S2A --> DB["1.07M Structure DB (COCONUT + PubChemLite + Train)"]
    S2B --> DB
    A --> S3["Stage 3: DeNovoSpectrum2Smiles (17.1M, Reranked by FP+CLIP)"]
    S1 --> E["Calibrated Multi-Stage Fusion & Tautomer InChIKey14 Deduplication"]
    DB --> E
    S3 --> E
    E --> OUT["submission.csv (<= 25 unique SMILES/molecule)"]
```

## Verified Local CV Results (`Val-Class1` / `Val-Class2` / `Val-Class3`)
All evaluations use leak-free splits (`125` `enveda-np-examples` timsTOF molecules for `Val-Class1`; `500` held-out natural products with all `33,056` matching spectra excluded from training/Stage 1 for `Val-Class23`). Full details in [three_stage_hybrid_benchmark.md](docs/reports/three_stage_hybrid_benchmark.md) and [TECH_DECISIONS.md](docs/TECH_DECISIONS.md).

| Component | Target Split | MRR@25 | Top-1 | Top-5 | Top-25 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Stage 1** (Spectral Retrieval) | `Val-Class1` (`125` mols) | **0.9460** | 92.0% | 97.6% | 99.2% |
| **Stage 2** (`0.80 FPNet + 0.20 DreaMS`) | `Val-Class2` (`236` in-DB mols) | **0.4521** | 30.9% | 62.7% | 87.3% |
| **Stage 3** (`DeNovo` + FP/CLIP Rerank) | `Val-Class3` (`264` out-of-DB mols) | **0.0890** | 8.3% | 9.8% | 9.8% |
| **Final 4-Model Blend** | Weighted (`0.40 C1 + 0.40 C2 + 0.20 C3`) | **0.5426** | — | — | — |

On `Val-Class1`, blended MRR@25 is `0.9449`; on `Val-Class2`, `0.3887`; on `Val-Class3`, `0.0456`.

## Final Kaggle Competition Result
- **Submission:** `59858965` (`Kernel v4`, CPU offline, `Internet disabled`, `RDKit 2026.03.3`) -> **Public MRR@25: `0.215`**, **Private MRR@25: `0.227`** (`SubmissionStatus.COMPLETE`).
- **CV vs. Hidden Test Gap:** Local CV assumed `40%` Class 1 / `40%` Class 2 / `20%` Class 3, whereas the unseen private test set shifts further toward Class 2/3 compounds missing from `train.parquet` and `COCONUT + PubChemLite`, and CPU inference capped Stage 3 sampling to 12 candidates per molecule.

## Project Structure
- `src/` — Core inference and modeling modules ([chemistry.py](src/chemistry.py), [spectra.py](src/spectra.py), [retrieval.py](src/retrieval.py), [fp_model.py](src/fp_model.py), [dreams_head.py](src/dreams_head.py), [denovo.py](src/denovo.py), [ensemble.py](src/ensemble.py), [metrics.py](src/metrics.py), [pipeline.py](src/pipeline.py))
- `scripts/` — Data prep, training, calibration, Kaggle packaging, and local verification scripts
- `notebooks/casmi26_submission.ipynb` — Offline Kaggle submission notebook (`Internet disabled`, `<= 9h`)
- `tests/` — Unit tests (`pytest`) covering chemistry, spectra, models, retrieval, and submission formatting
- `docs/` — [TECH_DECISIONS.md](docs/TECH_DECISIONS.md) and [three_stage_hybrid_benchmark.md](docs/reports/three_stage_hybrid_benchmark.md)

## Quick Start (Local Reproduction)
```powershell
# 1. Create Python 3.12 virtual environment and install dependencies
uv venv .venv --python 3.12 --seed
.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run unit test suite
.venv\Scripts\pytest.exe tests/ -v

# 3. Extract competition zip to data/raw/ and build CV + corpus + Stage 2 DB
.venv\Scripts\python.exe scripts\build_cv_and_struct_table.py
.venv\Scripts\python.exe scripts\build_training_corpus.py
.venv\Scripts\python.exe scripts\download_stage2_assets.py
.venv\Scripts\python.exe scripts\prepare_pubchemlite_and_bench.py
.venv\Scripts\python.exe scripts\build_candidate_db.py

# 4. Train Stage 2A (SpectrumFPNet), Stage 2B (DreaMSFPHead), Stage 3 (DeNovo)
.venv\Scripts\python.exe scripts\train_fp_net.py
.venv\Scripts\python.exe scripts\train_dreams_head.py
.venv\Scripts\python.exe scripts\train_denovo.py

# 5. Evaluate full 3-class CV, verify sample submission, and package Kaggle bundle
.venv\Scripts\python.exe scripts\eval_full_pipeline.py
.venv\Scripts\python.exe scripts\verify_submission_local.py
.venv\Scripts\python.exe scripts\prepare_kaggle_bundle.py
```

## Links & License
- [docs/TECH_DECISIONS.md](docs/TECH_DECISIONS.md)
- [docs/reports/three_stage_hybrid_benchmark.md](docs/reports/three_stage_hybrid_benchmark.md)
- [LICENSE](LICENSE) (MIT; external datasets `COCONUT` CC0, `PubChemLite` CC-BY, `DreaMS` MIT, competition data subject to Kaggle CC BY-NC 4.0 terms and excluded from this repository)
