"""Extract 80k DreaMS embeddings, train DreaMSFPHead, and benchmark Stage 2 ensemble."""

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chemistry import infer_neutral_mass
from src.dreams_head import DreaMSFPHead, load_dreams_torchscript, spec_to_dreams_array
from src.fp_model import (
    SpectrumFPNet,
    encode_adduct_id,
    extract_collision_energy_scalar,
    score_candidates_from_fp,
    unpack_fp_batch,
)
from src.spectra import clean_spectrum

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
EXT_DIR = ROOT / "data" / "external"
CAND_DIR = ROOT / "artifacts" / "candidate_db"
MODEL_DIR = ROOT / "artifacts" / "models"


@torch.inference_mode()
def embed_dreams_from_raw(
    dreams_model: torch.jit.ScriptModule,
    mzs_list: list,
    ints_list: list,
    precs: list[float],
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    n = len(precs)
    out = np.empty((n, 1024), dtype=np.float16)
    t0 = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        arr = np.stack([
            spec_to_dreams_array(mzs_list[i], ints_list[i], float(precs[i]))
            for i in range(start, end)
        ])
        x = torch.from_numpy(arr).to(device, non_blocking=True)
        emb = dreams_model(x)
        out[start:end] = emb.float().cpu().numpy().astype(np.float16)
        if (start // batch_size + 1) % 100 == 0 or end == n:
            print(f"  DreaMS embedded {end:,}/{n:,} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return out


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dreams_ckpt = EXT_DIR / "dreams" / "DreaMS_embedding_model_torchscript.pt"
    cache_train_npz = PROC_DIR / "dreams_train_80k.npz"
    cache_val_npz = PROC_DIR / "dreams_val_c23.npz"

    # Load raw Val-Class23 spectra
    val_meta = pl.read_parquet(PROC_DIR / "val_class23_meta.parquet")
    c23_rows = set(val_meta["row_idx"].to_list())
    val_df = (
        pl.scan_parquet(RAW_DIR / "train.parquet")
        .with_row_index("row_idx")
        .filter(pl.col("row_idx").is_in(list(c23_rows)))
        .collect()
        .join(val_meta.select(["row_idx", "molecule_id", "taut_ik14"]), on="row_idx", how="inner")
    )

    if not cache_train_npz.exists() or not cache_val_npz.exists():
        print("Loading DreaMS TorchScript on", device, flush=True)
        dreams_model = load_dreams_torchscript(dreams_ckpt, device)

        # Embed Val-Class23
        print(f"Embedding {len(val_df):,} Val-Class23 spectra with DreaMS...", flush=True)
        val_embs = embed_dreams_from_raw(
            dreams_model,
            val_df["ms2_mzs"].to_list(),
            val_df["ms2_normalized_intensities"].to_list(),
            val_df["precursor_mz"].to_list(),
            device,
        )
        np.savez_compressed(cache_val_npz, dreams_emb=val_embs)

        # Select ~80k high-diversity spectra from train_corpus (1-2 per ik14 across NP + enveda-180)
        corpus_meta = pl.read_parquet(
            PROC_DIR / "train_corpus.parquet",
            columns=["row_idx", "ingest_lib", "inchikey14", "struct_idx", "adduct_id", "mode_id", "log_ce", "neutral_mass", "is_np"],
        )
        np_sub = corpus_meta.filter(pl.col("is_np") == 1).sample(fraction=1.0, shuffle=True, seed=42).group_by("inchikey14").head(2)
        if len(np_sub) > 65000:
            np_sub = np_sub.sample(n=65000, seed=42)
        env_sub = corpus_meta.filter(pl.col("is_np") == 0).sample(n=min(15000, corpus_meta.filter(pl.col("is_np") == 0).height), seed=42)
        sel = pl.concat([np_sub.select(env_sub.columns), env_sub])
        sel_rows = set(sel["row_idx"].to_list())
        print(f"Loading raw MS2 for {len(sel_rows):,} diverse DreaMS training spectra...", flush=True)

        raw_sel = (
            pl.scan_parquet(RAW_DIR / "train.parquet")
            .with_row_index("row_idx")
            .filter(pl.col("row_idx").is_in(list(sel_rows)))
            .select(["row_idx", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"])
            .collect()
        )
        joined = sel.join(raw_sel, on="row_idx", how="inner")
        print(f"Embedding {len(joined):,} diverse training spectra with DreaMS...", flush=True)
        tr_embs = embed_dreams_from_raw(
            dreams_model,
            joined["ms2_mzs"].to_list(),
            joined["ms2_normalized_intensities"].to_list(),
            joined["precursor_mz"].to_list(),
            device,
        )
        np.savez_compressed(
            cache_train_npz,
            dreams_emb=tr_embs,
            struct_idx=joined["struct_idx"].to_numpy().astype(np.int32),
            adduct_id=joined["adduct_id"].to_numpy().astype(np.int64),
            mode_id=joined["mode_id"].to_numpy().astype(np.int64),
            log_ce=joined["log_ce"].to_numpy().astype(np.float32),
            neutral_mass=joined["neutral_mass"].to_numpy().astype(np.float32),
        )
        del dreams_model
        torch.cuda.empty_cache()

    # Train DreaMSFPHead on cached embeddings (~45 seconds!)
    tr_data = np.load(cache_train_npz)
    val_dreams_emb = np.load(cache_val_npz)["dreams_emb"].astype(np.float32)
    fps_npz = np.load(PROC_DIR / "train_corpus_fps.npz")
    morgan_packed = fps_npz["morgan_packed"]
    maccs_packed = fps_npz["maccs_packed"]

    tr_emb = torch.from_numpy(tr_data["dreams_emb"].astype(np.float32))
    tr_nm = torch.from_numpy(tr_data["neutral_mass"])
    tr_add = torch.from_numpy(tr_data["adduct_id"])
    tr_mode = torch.from_numpy(tr_data["mode_id"])
    tr_ce = torch.from_numpy(tr_data["log_ce"])
    tr_sidx = torch.from_numpy(tr_data["struct_idx"].astype(np.int64))

    ds = TensorDataset(tr_emb, tr_nm, tr_add, tr_mode, tr_ce, tr_sidx)
    loader = DataLoader(ds, batch_size=512, shuffle=True, drop_last=False)

    head = DreaMSFPHead(dreams_dim=1024, hidden_dim=768, proj_dim=256, dropout=0.15).to(device)
    epochs = 25
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(loader), eta_min=5e-5)

    # Load CV Candidate DB + SpectrumFPNet for side-by-side ensemble benchmark
    cand_meta = pl.read_parquet(CAND_DIR / "candidate_meta.parquet")
    keep_cv = ((cand_meta["in_coconut"] == 1) | (cand_meta["in_pubchemlite"] == 1) | (cand_meta["is_val_c23"] == 0)).to_numpy()
    cand_fps = np.load(CAND_DIR / "candidate_fps.npz")
    cv_meta = cand_meta.filter(pl.Series(keep_cv))
    cv_masses = cv_meta["exact_mass"].to_numpy()
    cv_iks = cv_meta["ik14"].to_list()
    in_coco = cv_meta["in_coconut"].to_numpy().astype(np.float32)
    cv_morg = cand_fps["morgan_packed"][keep_cv]
    cv_macc = cand_fps["maccs_packed"][keep_cv]

    # Precompute Val-Class23 metadata
    mol_ids = val_df["molecule_id"].to_list()
    raw_by_mol = dict(zip(mol_ids, val_df["inchikey14"].to_list()))
    taut_by_mol = dict(zip(mol_ids, val_df["taut_ik14"].to_list()))
    cand_ik_set = set(cv_iks)
    in_db_mols = [m for m in set(mol_ids) if raw_by_mol[m] in cand_ik_set or taut_by_mol[m] in cand_ik_set]

    val_nm = np.array([infer_neutral_mass(float(m), a) or float(m) for m, a in zip(val_df["precursor_mz"], val_df["adduct"])], dtype=np.float32)
    val_add = np.array([encode_adduct_id(a) for a in val_df["adduct"].to_list()], dtype=np.int64)
    val_mode = np.array([0 if m == "positive" else 1 for m in val_df["ionization_mode"].to_list()], dtype=np.int64)
    val_ce = np.array([np.log1p(extract_collision_energy_scalar(c)) for c in val_df["collision_energy_ev"].to_list()], dtype=np.float32)
    val_w = np.array([min(len(m), 20) / 20.0 for m in val_df["ms2_mzs"].to_list()], dtype=np.float32)

    by_mol: dict[str, list[int]] = defaultdict(list)
    for i, mid in enumerate(mol_ids):
        by_mol[mid].append(i)

    best_mrr = -1.0
    t_train = time.perf_counter()
    for ep in range(1, epochs + 1):
        head.train()
        l_sum = 0.0
        for emb_b, nm_b, add_b, mode_b, ce_b, sidx_b in loader:
            morg, macc = unpack_fp_batch(morgan_packed[sidx_b.numpy()], maccs_packed[sidx_b.numpy()])
            tgt_fp = torch.from_numpy(np.concatenate([morg, macc], axis=1)).to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = head(
                    emb_b.to(device), nm_b.to(device), add_b.to(device), mode_b.to(device), ce_b.to(device), target_fp=tgt_fp
                )
                loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            l_sum += float(loss.detach())

        if ep in (5, 10, 15, 20, 25):
            head.eval()
            with torch.no_grad():
                d_logits, d_emb = head.encode_features(
                    torch.from_numpy(val_dreams_emb).to(device),
                    torch.from_numpy(val_nm).to(device),
                    torch.from_numpy(val_add).to(device),
                    torch.from_numpy(val_mode).to(device),
                    torch.from_numpy(val_ce).to(device),
                )
                d_probs = torch.sigmoid(d_logits).cpu().numpy()
                d_embs = d_emb.cpu().numpy()

            rrs = []
            rel = 25.0 * 1e-6
            for mid in in_db_mols:
                idxs = by_mol[mid]
                ws = np.array([max(val_w[i], 0.1) for i in idxs], dtype=np.float32)
                ws /= ws.sum()
                mp = np.sum(d_probs[idxs] * ws[:, None], axis=0)
                me = np.sum(d_embs[idxs] * ws[:, None], axis=0)
                me /= max(float(np.linalg.norm(me)), 1e-8)
                qm = float(np.median(val_nm[idxs]))
                lo = int(np.searchsorted(cv_masses, qm * (1.0 - rel), side="left"))
                hi = int(np.searchsorted(cv_masses, qm * (1.0 + rel), side="right"))
                if hi <= lo:
                    rrs.append(0.0)
                    continue
                morg, macc = unpack_fp_batch(cv_morg[lo:hi], cv_macc[lo:hi])
                cfp = np.concatenate([morg, macc], axis=1)
                with torch.no_grad():
                    ce_mol = head.encode_molecule(torch.from_numpy(cfp).to(device)).cpu().numpy()
                ppm = np.abs(qm - cv_masses[lo:hi]) / qm * 1e6
                sc = score_candidates_from_fp(mp, cfp, me, ce_mol, ppm) + 0.015 * in_coco[lo:hi]
                order = np.argsort(sc)[::-1]
                seen = set()
                rank = None
                pos = 0
                for j in order:
                    ik = cv_iks[lo + int(j)]
                    if ik in seen:
                        continue
                    seen.add(ik)
                    pos += 1
                    if ik == raw_by_mol[mid] or ik == taut_by_mol[mid]:
                        rank = pos
                        break
                    if pos >= 25:
                        break
                rrs.append(1.0 / rank if rank is not None else 0.0)
            mrr = float(np.mean(rrs))
            print(f"Epoch {ep:02d}/25 | train_loss={l_sum/len(loader):.4f} | DreaMSFPHead Val-Class2 MRR@25={mrr:.4f} ({time.perf_counter()-t_train:.1f}s)", flush=True)
            if mrr > best_mrr:
                best_mrr = mrr
                torch.save({
                    "model_state": head.state_dict(),
                    "config": {"dreams_dim": 1024, "hidden_dim": 768, "proj_dim": 256, "dropout": 0.15},
                    "val_mrr@25": mrr,
                }, MODEL_DIR / "dreams_head_best.pt")

    # Now evaluate SpectrumFPNet + DreaMSFPHead Ensemble on Val-Class2!
    print("\nBenchmarking SpectrumFPNet + DreaMSFPHead Ensemble on Val-Class2...", flush=True)
    fp_ckpt = torch.load(MODEL_DIR / "fp_net_best.pt", map_location="cpu", weights_only=False)
    fp_model = SpectrumFPNet(**fp_ckpt["config"]).to(device).eval()
    fp_model.load_state_dict(fp_ckpt["model_state"])

    dh_ckpt = torch.load(MODEL_DIR / "dreams_head_best.pt", map_location="cpu", weights_only=False)
    head.load_state_dict(dh_ckpt["model_state"])
    head.eval()

    # SpectrumFPNet predictions on Val-Class23
    cleaned = []
    for r in val_df.iter_rows(named=True):
        cm, ci = clean_spectrum(r["ms2_mzs"], r["ms2_normalized_intensities"], precursor_mz=float(r["precursor_mz"]), min_rel_intensity=0.005, max_peaks=64)
        cleaned.append((cm, ci, float(r["precursor_mz"])))

    fp_probs_all, fp_embs_all = [], []
    with torch.no_grad():
        for start in range(0, len(cleaned), 256):
            end = min(start + 256, len(cleaned))
            n = end - start
            max_p = max(max((len(cleaned[i][0]) for i in range(start, end)), default=1), 1)
            mzs_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
            ints_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
            mask_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
            for k, i in enumerate(range(start, end)):
                cm, ci, _ = cleaned[i]
                if len(cm) > 0:
                    mzs_t[k, : len(cm)] = torch.from_numpy(cm)
                    ints_t[k, : len(ci)] = torch.from_numpy(ci)
                    mask_t[k, : len(cm)] = 1.0
            f_log, f_emb = fp_model.encode_spectrum(
                mzs_t, ints_t, mask_t,
                torch.from_numpy(val_df["precursor_mz"].to_numpy()[start:end].astype(np.float32)).to(device),
                torch.from_numpy(val_nm[start:end]).to(device),
                torch.from_numpy(val_add[start:end]).to(device),
                torch.from_numpy(val_mode[start:end]).to(device),
                torch.from_numpy(val_ce[start:end]).to(device),
            )
            fp_probs_all.append(torch.sigmoid(f_log).cpu().numpy())
            fp_embs_all.append(f_emb.cpu().numpy())

        d_log, d_emb = head.encode_features(
            torch.from_numpy(val_dreams_emb).to(device),
            torch.from_numpy(val_nm).to(device),
            torch.from_numpy(val_add).to(device),
            torch.from_numpy(val_mode).to(device),
            torch.from_numpy(val_ce).to(device),
        )
        d_probs_all = torch.sigmoid(d_log).cpu().numpy()
        d_embs_all = d_emb.cpu().numpy()

    fp_probs_arr = np.vstack(fp_probs_all)
    fp_embs_arr = np.vstack(fp_embs_all)

    # Precompute candidate scores from both models for fast weight sweep
    mol_scores = []
    rel = 25.0 * 1e-6
    for mid in in_db_mols:
        idxs = by_mol[mid]
        ws = np.array([max(val_w[i], 0.1) for i in idxs], dtype=np.float32)
        ws /= ws.sum()
        qm = float(np.median(val_nm[idxs]))
        lo = int(np.searchsorted(cv_masses, qm * (1.0 - rel), side="left"))
        hi = int(np.searchsorted(cv_masses, qm * (1.0 + rel), side="right"))
        if hi <= lo:
            continue
        morg, macc = unpack_fp_batch(cv_morg[lo:hi], cv_macc[lo:hi])
        cfp = np.concatenate([morg, macc], axis=1)
        ppm = np.abs(qm - cv_masses[lo:hi]) / qm * 1e6
        coco_b = 0.015 * in_coco[lo:hi]

        fp_mp = np.sum(fp_probs_arr[idxs] * ws[:, None], axis=0)
        fp_me = np.sum(fp_embs_arr[idxs] * ws[:, None], axis=0)
        fp_me /= max(float(np.linalg.norm(fp_me)), 1e-8)

        d_mp = np.sum(d_probs_all[idxs] * ws[:, None], axis=0)
        d_me = np.sum(d_embs_all[idxs] * ws[:, None], axis=0)
        d_me /= max(float(np.linalg.norm(d_me)), 1e-8)

        with torch.no_grad():
            cfp_t = torch.from_numpy(cfp).to(device)
            fp_ce = fp_model.encode_molecule(cfp_t).cpu().numpy()
            d_ce = head.encode_molecule(cfp_t).cpu().numpy()

        sc_fp = score_candidates_from_fp(fp_mp, cfp, fp_me, fp_ce, ppm) + coco_b
        sc_dr = score_candidates_from_fp(d_mp, cfp, d_me, d_ce, ppm) + coco_b
        mol_scores.append((raw_by_mol[mid], taut_by_mol[mid], cv_iks[lo:hi], sc_fp, sc_dr))

    results = {}
    for w_fp in (1.0, 0.8, 0.7, 0.6, 0.5, 0.0):
        rrs, t1, t5, t25 = [], 0, 0, 0
        for raw_ik, taut_ik, iks, sc_fp, sc_dr in mol_scores:
            sc = w_fp * sc_fp + (1.0 - w_fp) * sc_dr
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
        results[f"w_fp={w_fp:.1f}"] = {"mrr@25": round(float(np.mean(rrs)), 4), "top1": round(t1/n, 4), "top5": round(t5/n, 4), "top25": round(t25/n, 4)}
    print(json.dumps(results, indent=2), flush=True)
    (PROC_DIR / "stage2_dreams_ensemble_results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
