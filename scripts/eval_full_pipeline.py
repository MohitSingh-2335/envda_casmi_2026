"""Final unified 3-class CV benchmark (Stage 1 + Stage 2 [SpectrumFPNet+DreaMS] + Stage 3 DeNovo)."""

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chemistry import canonicalize_smiles, infer_neutral_mass, smiles_to_inchikey14
from src.ensemble import blend_ranked_candidates
from src.metrics import evaluate_mrr_at_k
from src.pipeline import run_stage2_predictions, run_stage3_predictions
from src.retrieval import load_mass_filtered_reference_index, retrieve_class1_candidates

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
EXT_DIR = ROOT / "data" / "external"
CAND_DIR = ROOT / "artifacts" / "candidate_db"
MODEL_DIR = ROOT / "artifacts" / "models"


def _load_full_queries(meta_path: Path) -> tuple[pl.DataFrame, dict[str, str], set[int]]:
    meta = pl.read_parquet(meta_path)
    rows = set(meta["row_idx"].to_list())
    df = (
        pl.scan_parquet(RAW_DIR / "train.parquet")
        .with_row_index("row_idx")
        .filter(pl.col("row_idx").is_in(list(rows)))
        .collect()
        .join(meta.select(["row_idx", "molecule_id", "taut_ik14"]), on="row_idx", how="inner")
    )
    truth = dict(zip(meta["molecule_id"].to_list(), meta["taut_ik14"].to_list()))
    return df, truth, rows


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_path = RAW_DIR / "train.parquet"
    struct_path = PROC_DIR / "train_unique_structs.parquet"
    fp_ckpt = MODEL_DIR / "fp_net_best.pt"
    denovo_ckpt = MODEL_DIR / "denovo_best.pt"
    dreams_bb = EXT_DIR / "dreams" / "DreaMS_embedding_model_torchscript.pt"
    dreams_head = MODEL_DIR / "dreams_head_best.pt"
    cand_meta_path = CAND_DIR / "candidate_meta.parquet"
    cand_fps_path = CAND_DIR / "candidate_fps.npz"

    val_c1_df, truth_c1, c1_rows = _load_full_queries(PROC_DIR / "val_class1_meta.parquet")
    val_c23_df, truth_c23, _ = _load_full_queries(PROC_DIR / "val_class23_meta.parquet")
    val_c23_excluded = set(pl.read_parquet(PROC_DIR / "val_class23_excluded_ik14.parquet")["taut_ik14"].to_list())

    cand_meta = pl.read_parquet(cand_meta_path)
    ext_iks = set(cand_meta.filter((pl.col("in_coconut") == 1) | (pl.col("in_pubchemlite") == 1))["ik14"].to_list())
    raw_c23 = dict(zip(val_c23_df["molecule_id"].to_list(), val_c23_df["inchikey14"].to_list()))
    truth_c2_ext = {m: ik for m, ik in truth_c23.items() if ik in ext_iks or raw_c23.get(m, "") in ext_iks}
    truth_c3_ext = {m: ik for m, ik in truth_c23.items() if m not in truth_c2_ext}

    cache_path = PROC_DIR / "cv_raw_candidates_v3.pkl"
    if cache_path.exists():
        cache = pickle.loads(cache_path.read_bytes())
        s1_c1, s1_c23 = cache["s1_c1"], cache["s1_c23"]
        s2_c1, s2_c23 = cache["s2_c1"], cache["s2_c23"]
        s3_c1, s3_c23 = cache["s3_c1"], cache["s3_c23"]
    else:
        # Reuse Stage 1 & Stage 3 from v2 cache if present to save runtime, recompute Stage 2 with DreaMS ensemble!
        v2_path = PROC_DIR / "cv_raw_candidates_v2.pkl"
        if v2_path.exists():
            v2 = pickle.loads(v2_path.read_bytes())
            s1_c1, s1_c23 = v2["s1_c1"], v2["s1_c23"]
        else:
            q1_masses = [infer_neutral_mass(float(m), a) for m, a in zip(val_c1_df["precursor_mz"], val_c1_df["adduct"])]
            idx1 = load_mass_filtered_reference_index(
                train_path, q1_masses, struct_path, tol_ppm=25.0, max_lib_ppm_err=40.0,
                exclude_taut_ik14=val_c23_excluded, exclude_row_indices=c1_rows,
            )
            s1_c1 = retrieve_class1_candidates(val_c1_df, idx1, tol_ppm=25.0)
            q23_masses = [infer_neutral_mass(float(m), a) for m, a in zip(val_c23_df["precursor_mz"], val_c23_df["adduct"])]
            idx23 = load_mass_filtered_reference_index(
                train_path, q23_masses, struct_path, tol_ppm=25.0, max_lib_ppm_err=40.0,
                exclude_taut_ik14=val_c23_excluded, exclude_row_indices=c1_rows,
            )
            s1_c23 = retrieve_class1_candidates(val_c23_df, idx23, tol_ppm=25.0)

        print("Running Stage 2 (SpectrumFPNet 0.8 + DreaMSFPHead 0.2)...", flush=True)
        s2_c1, fp_state_c1 = run_stage2_predictions(
            val_c1_df, fp_ckpt, cand_meta_path, cand_fps_path, device=device,
            exclude_val_c23_train_only=True, coconut_bonus=0.015,
            dreams_backbone_path=dreams_bb, dreams_head_ckpt_path=dreams_head, w_fp=0.80,
        )
        s2_c23, fp_state_c23 = run_stage2_predictions(
            val_c23_df, fp_ckpt, cand_meta_path, cand_fps_path, device=device,
            exclude_val_c23_train_only=True, coconut_bonus=0.015,
            dreams_backbone_path=dreams_bb, dreams_head_ckpt_path=dreams_head, w_fp=0.80,
        )

        print("Running Stage 3 (DeNovo reranked with ensembled FP state)...", flush=True)
        s3_c1 = run_stage3_predictions(val_c1_df, denovo_ckpt, fp_state_c1, device=device, fp_ckpt_path=fp_ckpt)
        s3_c23 = run_stage3_predictions(val_c23_df, denovo_ckpt, fp_state_c23, device=device, fp_ckpt_path=fp_ckpt)

        cache_path.write_bytes(pickle.dumps({
            "s1_c1": s1_c1, "s1_c23": s1_c23, "s2_c1": s2_c1, "s2_c23": s2_c23, "s3_c1": s3_c1, "s3_c23": s3_c23,
        }))

    report = {
        "stage1_only_class1": evaluate_mrr_at_k({m: [s for _, s, _ in v[:25]] for m, v in s1_c1.items()}, truth_c1),
        "stage2_ensemble_class1": evaluate_mrr_at_k({m: [s for _, s, _ in v[:25]] for m, v in s2_c1.items()}, truth_c1),
        "stage2_ensemble_class2_ext": evaluate_mrr_at_k({m: [s for _, s, _ in v[:25]] for m, v in s2_c23.items()}, truth_c2_ext),
        "stage3_only_class23": evaluate_mrr_at_k({m: [s for _, s, _ in v[:25]] for m, v in s3_c23.items()}, truth_c23),
        "stage3_only_class3_non_db": evaluate_mrr_at_k({m: [s for _, s, _ in v[:25]] for m, v in s3_c23.items()}, truth_c3_ext),
    }

    # Evaluate calibrated blend + concise fine check
    best_cfg = None
    best_obj = -1.0
    for s1_hi in (0.78, 0.82, 0.86):
        for s1_mid in (0.60, 0.68):
            for s1_b in (0.10, 0.15, 0.25):
                for s3_off in (-0.12, -0.08, -0.04):
                    b1 = blend_ranked_candidates(
                        s1_c1, s2_c1, s3_c1, s1_high_thresh=s1_hi, s1_mid_thresh=s1_mid,
                        s1_top_k_when_high=1, s1_bonus=s1_b, s3_offset=s3_off, s3_reserve=2,
                    )
                    b23 = blend_ranked_candidates(
                        s1_c23, s2_c23, s3_c23, s1_high_thresh=s1_hi, s1_mid_thresh=s1_mid,
                        s1_top_k_when_high=1, s1_bonus=s1_b, s3_offset=s3_off, s3_reserve=2,
                    )
                    m1 = evaluate_mrr_at_k(b1, truth_c1)["mrr@25"]
                    m2 = evaluate_mrr_at_k(b23, truth_c2_ext)["mrr@25"]
                    m3 = evaluate_mrr_at_k(b23, truth_c3_ext)["mrr@25"]
                    obj = 0.40 * m1 + 0.40 * m2 + 0.20 * m3
                    if obj > best_obj:
                        best_obj = obj
                        best_cfg = {
                            "s1_high_thresh": s1_hi,
                            "s1_mid_thresh": s1_mid,
                            "s1_top_k_when_high": 1,
                            "s1_bonus": s1_b,
                            "s3_offset": s3_off,
                            "s3_reserve": 2,
                            "blend_class1_mrr@25": round(m1, 4),
                            "blend_class2_mrr@25": round(m2, 4),
                            "blend_class3_mrr@25": round(m3, 4),
                            "weighted_mrr@25": round(obj, 4),
                        }

    report["best_ensemble_config"] = best_cfg
    report["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    print(json.dumps(report, indent=2), flush=True)
    (PROC_DIR / "full_cv_report.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
