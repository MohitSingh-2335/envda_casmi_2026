"""Run local offline inference on sample test.parquet to verify end-to-end submission format & speed."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import run_full_inference

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
EXT_DIR = ROOT / "data" / "external"
CAND_DIR = ROOT / "artifacts" / "candidate_db"
MODEL_DIR = ROOT / "artifacts" / "models"
SUB_DIR = ROOT / "submissions"
SUB_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    t0 = time.perf_counter()
    cfg = {
        "s1_high_thresh": 0.82,
        "s1_mid_thresh": 0.65,
        "s1_top_k_when_high": 1,
        "s1_bonus": 0.15,
        "s3_offset": -0.08,
        "s3_reserve": 2,
        "coconut_bonus": 0.015,
        "w_fp": 0.80,
    }
    cv_rep = PROC_DIR / "full_cv_report.json"
    if cv_rep.exists():
        rep = json.loads(cv_rep.read_text())
        if rep.get("best_ensemble_config"):
            bc = rep["best_ensemble_config"]
            cfg.update({
                "s1_high_thresh": bc["s1_high_thresh"],
                "s1_mid_thresh": bc["s1_mid_thresh"],
                "s1_top_k_when_high": bc["s1_top_k_when_high"],
                "s1_bonus": bc.get("s1_bonus", 0.15),
                "s3_offset": bc.get("s3_offset", -0.08),
                "s3_reserve": bc.get("s3_reserve", 2),
            })

    denovo_ckpt = MODEL_DIR / "denovo_best.pt"
    dreams_bb = EXT_DIR / "dreams" / "DreaMS_embedding_model_torchscript.pt"
    dreams_head = MODEL_DIR / "dreams_head_best.pt"
    sub_path = SUB_DIR / "submission.csv"

    sub_df = run_full_inference(
        train_parquet_path=RAW_DIR / "train.parquet",
        test_parquet_path=RAW_DIR / "test.parquet",
        sample_sub_path=RAW_DIR / "sample_submission.csv",
        output_csv_path=sub_path,
        fp_ckpt_path=MODEL_DIR / "fp_net_best.pt",
        cand_meta_path=CAND_DIR / "candidate_meta.parquet",
        cand_fps_path=CAND_DIR / "candidate_fps.npz",
        struct_table_path=PROC_DIR / "train_unique_structs.parquet",
        denovo_ckpt_path=denovo_ckpt if denovo_ckpt.exists() else None,
        dreams_backbone_path=dreams_bb if dreams_bb.exists() else None,
        dreams_head_ckpt_path=dreams_head if dreams_head.exists() else None,
        **cfg,
    )
    n_guesses = [len(s.split(";")) for s in sub_df["smiles"].tolist()]
    print(f"Verified local submission in {time.perf_counter() - t0:.1f}s -> {sub_path}")
    print(f"Rows: {len(sub_df)}, guesses min/median/max: {min(n_guesses)}/{sorted(n_guesses)[len(n_guesses)//2]}/{max(n_guesses)}")
    print(sub_df.head(5))


if __name__ == "__main__":
    main()
