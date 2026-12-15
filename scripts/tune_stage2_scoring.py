"""Fast CPU ablation of Stage 2 candidate ranking metrics (Tanimoto, Cosine, Log-Odds, CLIP, Priors)."""

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chemistry import infer_neutral_mass
from src.fp_model import (
    SpectrumFPNet,
    encode_adduct_id,
    extract_collision_energy_scalar,
    unpack_fp_batch,
)
from src.spectra import clean_spectrum

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
CAND_DIR = ROOT / "artifacts" / "candidate_db"
MODEL_DIR = ROOT / "artifacts" / "models"


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(MODEL_DIR / "fp_net_best.pt", map_location="cpu", weights_only=False)
    model = SpectrumFPNet(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model_state"])

    val_meta = pd.read_parquet(PROC_DIR / "val_class23_meta.parquet")
    c23_rows = set(val_meta["row_idx"].tolist())
    # Read train.parquet with row_idx
    import polars as pl

    val_df = (
        pl.scan_parquet(RAW_DIR / "train.parquet")
        .with_row_index("row_idx")
        .filter(pl.col("row_idx").is_in(list(c23_rows)))
        .collect()
        .join(pl.from_pandas(val_meta[["row_idx", "molecule_id", "taut_ik14"]]), on="row_idx", how="inner")
        .to_pandas()
    )

    cand_meta = pd.read_parquet(CAND_DIR / "candidate_meta.parquet")
    cand_fps = np.load(CAND_DIR / "candidate_fps.npz", allow_pickle=False)
    keep = ((cand_meta["in_coconut"] == 1) | (cand_meta["in_pubchemlite"] == 1) | (cand_meta["is_val_c23"] == 0)).to_numpy()
    cand_meta = cand_meta.loc[keep].reset_index(drop=True)
    cand_morg = cand_fps["morgan_packed"][keep]
    cand_macc = cand_fps["maccs_packed"][keep]
    cand_masses = cand_meta["exact_mass"].to_numpy(dtype=np.float64)
    cand_iks = cand_meta["ik14"].tolist()
    in_coco = cand_meta["in_coconut"].to_numpy(dtype=np.float32)
    in_pc = cand_meta["in_pubchemlite"].to_numpy(dtype=np.float32)

    # Precompute spectrum predictions
    mol_ids = val_df["molecule_id"].tolist()
    all_probs, all_embs, all_nm, all_w = [], [], [], []
    cleaned = []
    for r in val_df.itertuples(index=False):
        cm, ci = clean_spectrum(r.ms2_mzs, r.ms2_normalized_intensities, precursor_mz=float(r.precursor_mz), min_rel_intensity=0.005, max_peaks=64)
        nm = infer_neutral_mass(float(r.precursor_mz), r.adduct) or float(r.precursor_mz)
        cleaned.append((cm, ci, float(r.precursor_mz), float(nm), encode_adduct_id(r.adduct), 0 if r.ionization_mode == "positive" else 1, float(np.log1p(extract_collision_energy_scalar(r.collision_energy_ev)))))
        all_nm.append(nm)
        all_w.append(float(min(len(cm), 20)) / 20.0)

    bsz = 256
    for start in range(0, len(cleaned), bsz):
        chunk = cleaned[start : start + bsz]
        n = len(chunk)
        max_p = max(max((len(x[0]) for x in chunk), default=1), 1)
        mzs_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        ints_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        mask_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        for i, (cm, ci, *_rest) in enumerate(chunk):
            if len(cm) > 0:
                mzs_t[i, : len(cm)] = torch.from_numpy(cm)
                ints_t[i, : len(ci)] = torch.from_numpy(ci)
                mask_t[i, : len(cm)] = 1.0
        prec_t = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=device)
        nm_t = torch.tensor([x[3] for x in chunk], dtype=torch.float32, device=device)
        add_t = torch.tensor([x[4] for x in chunk], dtype=torch.long, device=device)
        mode_t = torch.tensor([x[5] for x in chunk], dtype=torch.long, device=device)
        ce_t = torch.tensor([x[6] for x in chunk], dtype=torch.float32, device=device)
        fp_logits, spec_emb = model.encode_spectrum(mzs_t, ints_t, mask_t, prec_t, nm_t, add_t, mode_t, ce_t)
        all_probs.append(torch.sigmoid(fp_logits).cpu().numpy())
        all_embs.append(spec_emb.cpu().numpy())

    probs_arr = np.vstack(all_probs)
    embs_arr = np.vstack(all_embs)

    by_mol: dict[str, list[int]] = defaultdict(list)
    for i, mid in enumerate(mol_ids):
        by_mol[mid].append(i)

    cand_ik_set = set(cand_iks)
    raw_by_mol = dict(zip(val_df["molecule_id"].tolist(), val_df["inchikey14"].tolist()))
    taut_by_mol = dict(zip(val_df["molecule_id"].tolist(), val_df["taut_ik14"].tolist()))
    in_db_mols = [m for m in by_mol if raw_by_mol[m] in cand_ik_set or taut_by_mol[m] in cand_ik_set]

    # Cache per-molecule candidate matrices for tol_ppm=25
    mol_cache = []
    rel = 25.0 * 1e-6
    for m in in_db_mols:
        idxs = by_mol[m]
        ws = np.array([max(all_w[i], 0.1) for i in idxs], dtype=np.float32)
        ws /= ws.sum()
        mean_prob = np.sum(probs_arr[idxs] * ws[:, None], axis=0)
        mean_emb = np.sum(embs_arr[idxs] * ws[:, None], axis=0)
        en = np.linalg.norm(mean_emb)
        if en > 0:
            mean_emb /= en
        q_mass = float(np.median([all_nm[i] for i in idxs]))
        lo = int(np.searchsorted(cand_masses, q_mass * (1.0 - rel), side="left"))
        hi = int(np.searchsorted(cand_masses, q_mass * (1.0 + rel), side="right"))
        morg, macc = unpack_fp_batch(cand_morg[lo:hi], cand_macc[lo:hi])
        cand_fp = np.concatenate([morg, macc], axis=1)
        cand_emb = model.encode_molecule(torch.from_numpy(cand_fp).to(device)).cpu().numpy()
        ppm_errs = np.abs(q_mass - cand_masses[lo:hi]) / q_mass * 1e6

        inter = cand_fp @ mean_prob
        tanimoto = inter / np.maximum(cand_fp.sum(axis=1) + mean_prob.sum() - inter, 1e-6)
        fp_cos = inter / ((np.linalg.norm(cand_fp, axis=1) + 1e-8) * (np.linalg.norm(mean_prob) + 1e-8))
        clip_sim = cand_emb @ mean_emb

        # Bernoulli log-likelihood (normalized per molecule for stable scaling)
        p_clip = np.clip(mean_prob, 1e-4, 1.0 - 1e-4)
        log_p = np.log(p_clip)
        log_1mp = np.log(1.0 - p_clip)
        bern = cand_fp @ log_p + (1.0 - cand_fp) @ log_1mp
        bern = (bern - bern.mean()) / (bern.std() + 1e-6)

        mol_cache.append((
            m,
            raw_by_mol[m],
            taut_by_mol[m],
            cand_iks[lo:hi],
            tanimoto,
            fp_cos,
            clip_sim,
            bern,
            ppm_errs,
            in_coco[lo:hi],
            in_pc[lo:hi],
        ))

    def eval_weights(w_tan: float, w_cos: float, w_clip: float, w_bern: float, mass_w: float, coco_b: float) -> dict[str, float]:
        rrs, t1, t5, t25 = [], 0, 0, 0
        for m, raw_ik, taut_ik, iks, tan, cos, clip, bern, ppm, coco, pc in mol_cache:
            sc = w_tan * tan + w_cos * cos + w_clip * clip + w_bern * bern
            if mass_w > 0:
                sc = sc * ((1.0 - mass_w) + mass_w * np.exp(-0.5 * (ppm / 6.0) ** 2))
            if coco_b > 0:
                sc = sc + coco_b * coco
            order = np.argsort(sc)[::-1]
            seen = set()
            rank = None
            pos = 0
            for j in order:
                ik = iks[int(j)]
                if ik in seen:
                    continue
                seen.add(ik)
                pos += 1
                if ik == raw_ik or ik == taut_ik:
                    rank = pos
                    break
                if pos >= 25:
                    break
            rrs.append(1.0 / rank if rank is not None else 0.0)
            t1 += int(rank == 1)
            t5 += int(rank is not None and rank <= 5)
            t25 += int(rank is not None)
        n = len(rrs)
        return {"mrr@25": round(float(np.mean(rrs)), 4), "top1": round(t1 / n, 4), "top5": round(t5 / n, 4), "top25": round(t25 / n, 4)}

    print("Baseline (0.55 tan, 0.25 cos, 0.20 clip, 0.00 bern, 0.10 mass):", eval_weights(0.55, 0.25, 0.20, 0.0, 0.10, 0.0))
    best_nob = None
    best_nob_cfg = None
    best = None
    best_cfg = None
    for w_tan in (0.30, 0.45, 0.60):
        for w_clip in (0.40, 0.60, 0.80, 1.00):
            for w_bern in (0.0, 0.03, 0.05, 0.08):
                for mass_w in (0.05, 0.10):
                    r0 = eval_weights(w_tan, 0.15, w_clip, w_bern, mass_w, 0.0)
                    if best_nob is None or r0["mrr@25"] > best_nob["mrr@25"]:
                        best_nob = r0
                        best_nob_cfg = (w_tan, 0.15, w_clip, w_bern, mass_w, 0.0)
                    for coco_b in (0.015, 0.025):
                        res = eval_weights(w_tan, 0.15, w_clip, w_bern, mass_w, coco_b)
                        if best is None or res["mrr@25"] > best["mrr@25"]:
                            best = res
                            best_cfg = (w_tan, 0.15, w_clip, w_bern, mass_w, coco_b)
    print(f"Best (no coconut bonus) {best_nob_cfg}: {best_nob}")
    print(f"Best (with coconut bonus) {best_cfg}: {best} (elapsed {time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
