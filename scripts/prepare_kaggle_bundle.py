"""Assemble private Kaggle dataset bundle and generate clean offline submission notebook."""

import json
import shutil
import zipfile
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_DIR = ROOT / "artifacts" / "kaggle_bundle"
NB_DIR = ROOT / "notebooks"
NB_PATH = NB_DIR / "casmi26_submission.ipynb"


def build_bundle() -> None:
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    # Package src/ into a clean zip and copy offline Linux rdkit wheels directly
    src_zip = BUNDLE_DIR / "src_pkg.zip"
    with zipfile.ZipFile(src_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for py_file in sorted((ROOT / "src").glob("*.py")):
            zf.write(py_file, arcname=f"src/{py_file.name}")

    files_to_copy = [
        (ROOT / "artifacts" / "candidate_db" / "candidate_meta.parquet", "candidate_meta.parquet"),
        (ROOT / "artifacts" / "candidate_db" / "candidate_fps.npz", "candidate_fps.npz"),
        (ROOT / "data" / "processed" / "train_unique_structs.parquet", "train_unique_structs.parquet"),
        (ROOT / "artifacts" / "models" / "fp_net_best.pt", "fp_net_best.pt"),
    ]
    for whl in sorted((ROOT / "artifacts" / "kaggle_wheels").glob("*.whl")):
        files_to_copy.append((whl, whl.name))

    denovo_ckpt = ROOT / "artifacts" / "models" / "denovo_best.pt"
    if denovo_ckpt.exists():
        files_to_copy.append((denovo_ckpt, "denovo_best.pt"))

    dreams_bb = ROOT / "data" / "external" / "dreams" / "DreaMS_embedding_model_torchscript.pt"
    dreams_head = ROOT / "artifacts" / "models" / "dreams_head_best.pt"
    if dreams_bb.exists() and dreams_head.exists():
        files_to_copy.append((dreams_bb, "DreaMS_embedding_model_torchscript.pt"))
        files_to_copy.append((dreams_head, "dreams_head_best.pt"))

    cv_report = ROOT / "data" / "processed" / "full_cv_report.json"
    if cv_report.exists():
        files_to_copy.append((cv_report, "full_cv_report.json"))

    total_bytes = src_zip.stat().st_size
    for src_path, rel_name in files_to_copy:
        dst_path = BUNDLE_DIR / rel_name
        shutil.copy2(src_path, dst_path)
        total_bytes += dst_path.stat().st_size

    meta = {
        "title": "CASMI 2026 Hybrid Artifacts",
        "id": "mohitsingh955/casmi26-hybrid-artifacts",
        "licenses": [{"name": "MIT"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"Prepared Kaggle bundle at {BUNDLE_DIR} ({total_bytes / 1e6:.1f} MB)")


def build_notebook(enable_gpu: bool = False) -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Enveda CASMI 2026 — Hybrid 3-Stage Offline Inference\n\n"
            "Predicts up to 25 ranked 2D SMILES per `molecule_id` from LC-MS/MS spectra across all three novelty classes:\n"
            "1. **Stage 1 (Class 1 — Spectral Library Retrieval):** Neutral-mass-indexed search over `train.parquet` with precursor-removed cosine, modified cosine, and spectral entropy similarity.\n"
            "2. **Stage 2 (Class 2 — Fingerprint & Contrastive Retrieval):** `SpectrumFPNet` predicts Morgan-2048 + MACCS-167 + CLIP embeddings to rank mass-filtered COCONUT + PubChemLite + Train candidate structures.\n"
            "3. **Stage 3 (Class 3 — De Novo & Ensemble Fusion):** Mass/adduct-conditioned Transformer de novo fallback + calibrated fusion deduplicated by RDKit `2026.03.3` tautomer-canonicalized `InChIKey14`."
        ),
        nbf.v4.new_code_cell(
            "import json\n"
            "import subprocess\n"
            "import sys\n"
            "import time\n"
            "import zipfile\n"
            "from pathlib import Path\n\n"
            "ART_DIR = None\n"
            "for p in Path('/kaggle/input').rglob('fp_net_best.pt'):\n"
            "    ART_DIR = p.parent\n"
            "    break\n"
            "if ART_DIR is None:\n"
            "    ART_DIR = Path('artifacts/kaggle_bundle')\n\n"
            "print('ART_DIR contents:', [p.name for p in sorted(ART_DIR.iterdir())])\n"
            "try:\n"
            "    import rdkit\n"
            "except ImportError:\n"
            "    whls = sorted(ART_DIR.rglob('*.whl'))\n"
            "    if not whls:\n"
            "        raise RuntimeError(f'No rdkit wheel found under {ART_DIR}')\n"
            "    whl_dir = whls[0].parent\n"
            "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', '--no-deps', '--find-links', str(whl_dir), 'rdkit==2026.3.3'])\n"
            "    import rdkit\n\n"
            "import torch\n\n"
            "print('Python:', sys.version.split()[0], '| RDKit:', rdkit.__version__, '| Torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())\n"
            "COMP_DIR = Path('/kaggle/input/competitions/enveda-CASMI26-molecule-id-mass-spectra')\n"
            "if not COMP_DIR.exists():\n"
            "    COMP_DIR = Path('/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra')\n\n"
            "chem_hits = list(ART_DIR.rglob('chemistry.py'))\n"
            "if chem_hits:\n"
            "    CODE_DIR = chem_hits[0].parent.parent\n"
            "elif (ART_DIR / 'src_pkg.zip').exists():\n"
            "    CODE_DIR = Path('/tmp/casmi_code') if Path('/kaggle').exists() else Path('artifacts/tmp_code')\n"
            "    CODE_DIR.mkdir(parents=True, exist_ok=True)\n"
            "    with zipfile.ZipFile(ART_DIR / 'src_pkg.zip') as zf:\n"
            "        zf.extractall(CODE_DIR)\n"
            "else:\n"
            "    raise RuntimeError(f'src package not found under {ART_DIR}')\n\n"
            "print('COMP_DIR:', COMP_DIR)\n"
            "print('CODE_DIR:', CODE_DIR)\n"
            "sys.path.insert(0, str(CODE_DIR))"
        ),
        nbf.v4.new_markdown_cell("## Run 3-Stage Hybrid Inference & Validate `submission.csv`"),
        nbf.v4.new_code_cell(
            "from src.pipeline import run_full_inference\n\n"
            "t0 = time.perf_counter()\n"
            "cfg = {\n"
            "    's1_high_thresh': 0.82,\n"
            "    's1_mid_thresh': 0.65,\n"
            "    's1_top_k_when_high': 1,\n"
            "    's1_bonus': 0.15,\n"
            "    's3_offset': -0.08,\n"
            "    's3_reserve': 2,\n"
            "    'coconut_bonus': 0.015,\n"
            "    'w_fp': 0.80,\n"
            "}\n"
            "cv_cfg_path = ART_DIR / 'full_cv_report.json'\n"
            "if cv_cfg_path.exists():\n"
            "    rep = json.loads(cv_cfg_path.read_text())\n"
            "    if rep.get('best_ensemble_config'):\n"
            "        bc = rep['best_ensemble_config']\n"
            "        cfg.update({\n"
            "            's1_high_thresh': bc['s1_high_thresh'],\n"
            "            's1_mid_thresh': bc['s1_mid_thresh'],\n"
            "            's1_top_k_when_high': bc['s1_top_k_when_high'],\n"
            "            's1_bonus': bc.get('s1_bonus', 0.15),\n"
            "            's3_offset': bc.get('s3_offset', -0.08),\n"
            "            's3_reserve': bc.get('s3_reserve', 2),\n"
            "        })\n"
            "print('Using ensemble config:', cfg)\n\n"
            "denovo_path = ART_DIR / 'denovo_best.pt'\n"
            "dreams_bb_path = ART_DIR / 'DreaMS_embedding_model_torchscript.pt'\n"
            "dreams_head_path = ART_DIR / 'dreams_head_best.pt'\n"
            "out_dir = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('submissions')\n"
            "out_dir.mkdir(parents=True, exist_ok=True)\n"
            "sub_path = out_dir / 'submission.csv'\n\n"
            "sub_df = run_full_inference(\n"
            "    train_parquet_path=COMP_DIR / 'train.parquet',\n"
            "    test_parquet_path=COMP_DIR / 'test.parquet',\n"
            "    sample_sub_path=COMP_DIR / 'sample_submission.csv',\n"
            "    output_csv_path=sub_path,\n"
            "    fp_ckpt_path=ART_DIR / 'fp_net_best.pt',\n"
            "    cand_meta_path=ART_DIR / 'candidate_meta.parquet',\n"
            "    cand_fps_path=ART_DIR / 'candidate_fps.npz',\n"
            "    struct_table_path=ART_DIR / 'train_unique_structs.parquet',\n"
            "    denovo_ckpt_path=denovo_path if denovo_path.exists() else None,\n"
            "    dreams_backbone_path=dreams_bb_path if dreams_bb_path.exists() else None,\n"
            "    dreams_head_ckpt_path=dreams_head_path if dreams_head_path.exists() else None,\n"
            "    **cfg,\n"
            ")\n"
            "print(f'Completed submission ({len(sub_df)} rows) in {time.perf_counter() - t0:.1f}s')\n"
            "print(sub_df.head(5))"
        ),
    ]
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    }
    nbf.write(nb, str(NB_PATH))

    kernel_meta = {
        "id": "mohitsingh955/casmi-2026-hybrid-submission",
        "title": "CASMI 2026 Hybrid Submission",
        "code_file": "casmi26_submission.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "true" if enable_gpu else "false",
        "enable_tpu": "false",
        "enable_internet": "false",
        "dataset_sources": ["mohitsingh955/casmi26-hybrid-artifacts"],
        "competition_sources": ["enveda-CASMI26-molecule-id-mass-spectra"],
        "kernel_sources": [],
        "model_sources": [],
    }
    (NB_DIR / "kernel-metadata.json").write_text(json.dumps(kernel_meta, indent=2))
    print("Wrote Kaggle notebook and kernel-metadata.json ->", NB_DIR)


def main() -> None:
    build_bundle()
    build_notebook(enable_gpu=False)


if __name__ == "__main__":
    main()
