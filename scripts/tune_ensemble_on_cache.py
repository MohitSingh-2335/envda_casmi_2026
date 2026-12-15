"""Zero-GPU-cost ensemble calibration using cached cv_raw_candidates_v2.pkl."""

import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chemistry import canonicalize_smiles, smiles_to_inchikey14
from src.metrics import evaluate_mrr_at_k

PROC_DIR = ROOT / "data" / "processed"
CAND_DIR = ROOT / "artifacts" / "candidate_db"


def main() -> None:
    t0 = time.perf_counter()
    cache = pickle.loads((PROC_DIR / "cv_raw_candidates_v2.pkl").read_bytes())
    s1_c1, s1_c23 = cache["s1_c1"], cache["s1_c23"]
    s2_c1, s2_c23 = cache["s2_c1"], cache["s2_c23"]
    s3_c1, s3_c23 = cache["s3_c1"], cache["s3_c23"]

    val_c1_meta = pl.read_parquet(PROC_DIR / "val_class1_meta.parquet")
    val_c23_meta = pl.read_parquet(PROC_DIR / "val_class23_meta.parquet")
    truth_c1 = dict(zip(val_c1_meta["molecule_id"].to_list(), val_c1_meta["taut_ik14"].to_list()))
    truth_c23 = dict(zip(val_c23_meta["molecule_id"].to_list(), val_c23_meta["taut_ik14"].to_list()))

    cand_meta = pl.read_parquet(CAND_DIR / "candidate_meta.parquet")
    ext_iks = set(cand_meta.filter((pl.col("in_coconut") == 1) | (pl.col("in_pubchemlite") == 1))["ik14"].to_list())
    raw_c23 = dict(zip(val_c23_meta["molecule_id"].to_list(), val_c23_meta["inchikey14"].to_list()))
    truth_c2_ext = {m: ik for m, ik in truth_c23.items() if ik in ext_iks or raw_c23.get(m, "") in ext_iks}
    truth_c3_ext = {m: ik for m, ik in truth_c23.items() if m not in truth_c2_ext}

    # Pre-canonicalize tautomer ik14 for instant evaluation
    def prep(raw_dict):
        out = {}
        for mid, lst in raw_dict.items():
            seen = set()
            clean_lst = []
            for ik, smi, sc in lst:
                c = canonicalize_smiles(smi)
                if not c:
                    continue
                tik = smiles_to_inchikey14(c, tautomer_canon=True)
                if not tik or tik in seen:
                    continue
                seen.add(tik)
                clean_lst.append((tik, c, float(sc)))
            out[mid] = clean_lst
        return out

    p1_c1, p2_c1, p3_c1 = prep(s1_c1), prep(s2_c1), prep(s3_c1)
    p1_c23, p2_c23, p3_c23 = prep(s1_c23), prep(s2_c23), prep(s3_c23)

    def fast_mrr(preds_ik: dict[str, list[str]], truth: dict[str, str]) -> float:
        rrs = []
        for mid, tik in truth.items():
            lst = preds_ik.get(mid, [])
            try:
                rank = lst.index(tik) + 1
                rrs.append(1.0 / rank if rank <= 25 else 0.0)
            except ValueError:
                rrs.append(0.0)
        return float(np.mean(rrs))

    def fuse_fast(p1, p2, p3, s1_hi, s1_mid, s1_k, s1_bonus, s3_off, s3_res):
        all_mols = set(p1.keys()) | set(p2.keys()) | set(p3.keys())
        out = {}
        for mid in all_mols:
            c1 = p1.get(mid, [])
            c2 = p2.get(mid, [])
            c3 = p3.get(mid, [])
            best1 = c1[0][2] if c1 else 0.0

            # Unified score pool for S2 + S3 + optional S1 additive evidence
            pool: dict[str, float] = {}
            for ik, _, sc in c2:
                pool[ik] = max(pool.get(ik, -1e9), sc)
            for ik, _, sc in c3:
                adj = sc + s3_off
                if ik in pool:
                    pool[ik] = max(pool[ik], adj) + 0.08
                else:
                    pool[ik] = adj
            if s1_bonus > 0.0:
                for ik, _, sc in c1[:10]:
                    pool[ik] = max(pool.get(ik, 0.0), 0.0) + s1_bonus * sc

            merged = sorted(pool.items(), key=lambda x: x[1], reverse=True)
            ordered: list[str] = []
            seen: set[str] = set()

            def push(iks: list[str], lim: int = 25):
                added = 0
                for ik in iks:
                    if len(ordered) >= 25 or added >= lim:
                        return
                    if ik not in seen:
                        seen.add(ik)
                        ordered.append(ik)
                        added += 1

            if best1 >= s1_hi:
                push([x[0] for x in c1], s1_k)
                push([x[0] for x in merged], 25)
            elif best1 >= s1_mid:
                # Single top spectral hit only if s1_mid, or pure merged if s1_bonus>0
                push([x[0] for x in c1], 1)
                push([x[0] for x in merged], 25)
            else:
                cap = 25 - min(len(c3), s3_res) if s3_res > 0 and c3 else 25
                push([x[0] for x in merged], cap)
                push([x[0] for x in c3], 25)
                push([x[0] for x in merged], 25)
            out[mid] = ordered[:25]
        return out

    best_cfg = None
    best_obj = -1.0
    for s1_hi in (0.82, 0.88, 0.93):
        for s1_mid in (0.65, 0.75):
            for s1_k in (1, 2):
                for s1_b in (0.0, 0.15, 0.30):
                    for s3_off in (-0.50, -0.30, -0.18, -0.08):
                        f1 = fuse_fast(p1_c1, p2_c1, p3_c1, s1_hi, s1_mid, s1_k, s1_b, s3_off, 2)
                        f23 = fuse_fast(p1_c23, p2_c23, p3_c23, s1_hi, s1_mid, s1_k, s1_b, s3_off, 2)
                        m1 = fast_mrr(f1, truth_c1)
                        m2 = fast_mrr(f23, truth_c2_ext)
                        m3 = fast_mrr(f23, truth_c3_ext)
                        obj = 0.40 * m1 + 0.40 * m2 + 0.20 * m3
                        if obj > best_obj:
                            best_obj = obj
                            best_cfg = {
                                "s1_high_thresh": s1_hi,
                                "s1_mid_thresh": s1_mid,
                                "s1_top_k_when_high": s1_k,
                                "s1_bonus": s1_b,
                                "s3_offset": s3_off,
                                "s3_reserve": 2,
                                "blend_class1_mrr@25": round(m1, 4),
                                "blend_class2_mrr@25": round(m2, 4),
                                "blend_class3_mrr@25": round(m3, 4),
                                "weighted_mrr@25": round(obj, 4),
                            }

    print(f"Swept in {time.perf_counter() - t0:.2f}s. Best config:")
    print(json.dumps(best_cfg, indent=2))


if __name__ == "__main__":
    main()
