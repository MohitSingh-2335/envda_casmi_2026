"""Train Stage 2 SpectrumFPNet (Morgan-2048 + MACCS-167 + CLIP contrastive) on RTX 4050."""

import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chemistry import infer_neutral_mass
from src.fp_model import (
    SpectrumFPNet,
    encode_adduct_id,
    extract_collision_energy_scalar,
    score_candidates_from_fp,
    unpack_fp_batch,
)
from src.metrics import evaluate_mrr_at_k
from src.spectra import clean_spectrum

PROC_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
CAND_DIR = ROOT / "artifacts" / "candidate_db"
MODEL_DIR = ROOT / "artifacts" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class SpectrumFPDataset(Dataset):
    def __init__(self, df: pl.DataFrame, augment: bool = True):
        self.mzs = [np.asarray(x, dtype=np.float32) for x in df["clean_mzs"].to_list()]
        self.ints = [np.asarray(x, dtype=np.float32) for x in df["clean_ints"].to_list()]
        self.struct_idx = df["struct_idx"].to_numpy().astype(np.int64)
        self.adduct_id = df["adduct_id"].to_numpy().astype(np.int64)
        self.mode_id = df["mode_id"].to_numpy().astype(np.int64)
        self.log_ce = df["log_ce"].to_numpy().astype(np.float32)
        self.prec_mz = df["precursor_mz"].to_numpy().astype(np.float32)
        self.nmass = df["neutral_mass"].to_numpy().astype(np.float32)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.struct_idx)

    def __getitem__(self, idx: int):
        mz = self.mzs[idx][:64]
        inten = self.ints[idx][:64]
        nmass = float(self.nmass[idx])
        pmz = float(self.prec_mz[idx])

        if self.augment and len(mz) > 5:
            # Random intensity jitter + light peak dropout for cross-instrument robustness
            keep = np.random.random(len(mz)) > 0.08
            if np.sum(keep) >= 4:
                mz = mz[keep]
                inten = inten[keep]
            jitter = np.exp(np.random.normal(0.0, 0.15, size=len(inten))).astype(np.float32)
            inten = inten * jitter
            norm = float(np.linalg.norm(inten))
            if norm > 0.0:
                inten = inten / norm
            # Tiny +-4 ppm precursor mass jitter
            ppm_jit = float(np.random.normal(0.0, 3.0)) * 1e-6
            nmass = nmass * (1.0 + ppm_jit)
            pmz = pmz * (1.0 + ppm_jit)

        return (
            mz,
            inten,
            pmz,
            nmass,
            int(self.adduct_id[idx]),
            int(self.mode_id[idx]),
            float(self.log_ce[idx]),
            int(self.struct_idx[idx]),
        )


def make_collate_fn(morgan_packed: np.ndarray, maccs_packed: np.ndarray):
    def collate(batch):
        bsz = len(batch)
        max_p = max(len(x[0]) for x in batch)
        mzs = np.zeros((bsz, max_p), dtype=np.float32)
        ints = np.zeros((bsz, max_p), dtype=np.float32)
        mask = np.zeros((bsz, max_p), dtype=np.float32)

        prec = np.empty(bsz, dtype=np.float32)
        nmass = np.empty(bsz, dtype=np.float32)
        add_id = np.empty(bsz, dtype=np.int64)
        mode_id = np.empty(bsz, dtype=np.int64)
        log_ce = np.empty(bsz, dtype=np.float32)
        s_idx = np.empty(bsz, dtype=np.int64)

        for i, (mz, inten, pmz, nm, aid, mid, lce, si) in enumerate(batch):
            n = len(mz)
            mzs[i, :n] = mz
            ints[i, :n] = inten
            mask[i, :n] = 1.0
            prec[i] = pmz
            nmass[i] = nm
            add_id[i] = aid
            mode_id[i] = mid
            log_ce[i] = lce
            s_idx[i] = si

        morg, macc = unpack_fp_batch(morgan_packed[s_idx], maccs_packed[s_idx])
        target_fp = np.concatenate([morg, macc], axis=1)

        return {
            "mzs": torch.from_numpy(mzs),
            "intensities": torch.from_numpy(ints),
            "peak_mask": torch.from_numpy(mask),
            "precursor_mz": torch.from_numpy(prec),
            "neutral_mass": torch.from_numpy(nmass),
            "adduct_id": torch.from_numpy(add_id),
            "mode_id": torch.from_numpy(mode_id),
            "log_ce": torch.from_numpy(log_ce),
            "target_fp": torch.from_numpy(target_fp),
        }

    return collate


@torch.inference_mode()
def evaluate_class2_fast(
    model: SpectrumFPNet,
    val_df: pl.DataFrame,
    cand_masses: np.ndarray,
    cand_iks: list[str],
    cand_smiles: list[str],
    cand_morg_packed: np.ndarray,
    cand_macc_packed: np.ndarray,
    device: torch.device,
    tol_ppm: float = 25.0,
) -> dict[str, float]:
    """Evaluate fast Class 2 MRR@25 on Val-Class23 molecules present in Candidate DB."""
    model.eval()
    mol_ids = val_df["molecule_id"].to_list()
    truth = dict(zip(mol_ids, val_df["taut_ik14"].to_list()))

    # Encode all validation spectra in batches
    all_probs, all_embs, all_nmasses, all_weights = [], [], [], []
    bsz = 256
    raw_mzs = val_df["ms2_mzs"].to_list()
    raw_ints = val_df["ms2_normalized_intensities"].to_list()
    precs = val_df["precursor_mz"].to_list()
    adds = val_df["adduct"].to_list()
    modes = val_df["ionization_mode"].to_list()
    ces = val_df["collision_energy_ev"].to_list()

    cleaned = []
    for mz, inten, pmz, add, mode, ce in zip(raw_mzs, raw_ints, precs, adds, modes, ces):
        cm, ci = clean_spectrum(mz, inten, precursor_mz=float(pmz), min_rel_intensity=0.005, max_peaks=64)
        nm = infer_neutral_mass(float(pmz), add) or float(pmz)
        cleaned.append((
            cm,
            ci,
            float(pmz),
            float(nm),
            encode_adduct_id(add),
            0 if mode == "positive" else 1,
            float(np.log1p(extract_collision_energy_scalar(ce))),
        ))
        all_nmasses.append(nm)
        all_weights.append(float(min(len(cm), 20)) / 20.0)

    for start in range(0, len(cleaned), bsz):
        chunk = cleaned[start : start + bsz]
        n = len(chunk)
        max_p = max((len(x[0]) for x in chunk), default=1)
        max_p = max(max_p, 1)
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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            fp_logits, spec_emb = model.encode_spectrum(mzs_t, ints_t, mask_t, prec_t, nm_t, add_t, mode_t, ce_t)
        all_probs.append(torch.sigmoid(fp_logits.float()).cpu().numpy())
        all_embs.append(spec_emb.float().cpu().numpy())

    probs_arr = np.vstack(all_probs)
    embs_arr = np.vstack(all_embs)

    # Pool predicted probabilities & embeddings per molecule_id
    by_mol: dict[str, list[int]] = defaultdict(list)
    for idx, mid in enumerate(mol_ids):
        by_mol[mid].append(idx)

    rel = tol_ppm * 1e-6
    preds_by_mol: dict[str, list[str]] = {}
    for mid, idxs in by_mol.items():
        ws = np.array([max(all_weights[i], 0.1) for i in idxs], dtype=np.float32)
        ws /= ws.sum()
        mean_prob = np.sum(probs_arr[idxs] * ws[:, None], axis=0)
        mean_emb = np.sum(embs_arr[idxs] * ws[:, None], axis=0)
        enorm = np.linalg.norm(mean_emb)
        if enorm > 0:
            mean_emb = mean_emb / enorm
        q_mass = float(np.median([all_nmasses[i] for i in idxs]))

        lo = int(np.searchsorted(cand_masses, q_mass * (1.0 - rel), side="left"))
        hi = int(np.searchsorted(cand_masses, q_mass * (1.0 + rel), side="right"))
        if hi <= lo:
            preds_by_mol[mid] = []
            continue

        morg, macc = unpack_fp_batch(cand_morg_packed[lo:hi], cand_macc_packed[lo:hi])
        cand_fp = np.concatenate([morg, macc], axis=1)
        with torch.no_grad():
            cand_emb = model.encode_molecule(torch.from_numpy(cand_fp).to(device)).float().cpu().numpy()
        ppm_errs = np.abs(q_mass - cand_masses[lo:hi]) / q_mass * 1e6
        scores = score_candidates_from_fp(mean_prob, cand_fp, mean_emb, cand_emb, ppm_errs)
        order = np.argsort(scores)[::-1]
        # Fast exact-key deduplication & RR@25 using precomputed cand_iks (avoids 20k RDKit calls/epoch)
        seen_ik: set[str] = set()
        ranked_iks: list[str] = []
        ranked_smiles: list[str] = []
        for j in order:
            ik = cand_iks[lo + int(j)]
            if ik not in seen_ik:
                seen_ik.add(ik)
                ranked_iks.append(ik)
                ranked_smiles.append(cand_smiles[lo + int(j)])
                if len(ranked_iks) >= 25:
                    break
        preds_by_mol[mid] = (ranked_iks, ranked_smiles)

    # Fast MRR@25 on precomputed InChIKey14 for epoch monitoring
    cand_ik_set = set(cand_iks)
    raw_by_mol = dict(zip(val_df["molecule_id"].to_list(), val_df["inchikey14"].to_list()))
    in_db_raw = {m: raw_by_mol[m] for m in truth if raw_by_mol.get(m, "") in cand_ik_set or truth[m] in cand_ik_set}

    rrs, t1, t5, t25 = [], 0, 0, 0
    for m, raw_ik in in_db_raw.items():
        taut_ik = truth[m]
        iks = preds_by_mol.get(m, ([], []))[0]
        rank = next((i + 1 for i, pk in enumerate(iks) if pk == raw_ik or pk == taut_ik), None)
        rr = 1.0 / rank if rank is not None else 0.0
        rrs.append(rr)
        t1 += int(rank == 1)
        t5 += int(rank is not None and rank <= 5)
        t25 += int(rank is not None)
    n = max(len(rrs), 1)
    return {
        "val_in_db_mrr@25": float(np.mean(rrs)) if rrs else 0.0,
        "val_in_db_top1": t1 / n,
        "val_in_db_top5": t5 / n,
        "val_in_db_top25": t25 / n,
        "val_in_db_n": float(len(rrs)),
        "val_all_mrr@25": float(np.sum(rrs) / max(len(truth), 1)),
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training SpectrumFPNet on {device}", flush=True)

    train_df = pl.read_parquet(PROC_DIR / "train_corpus.parquet")
    fps_npz = np.load(PROC_DIR / "train_corpus_fps.npz", allow_pickle=False)
    morgan_packed = fps_npz["morgan_packed"]
    maccs_packed = fps_npz["maccs_packed"]

    # Weight natural products and non-Val enveda-np higher
    is_np = train_df["is_np"].to_numpy()
    libs = train_df["ingest_lib"].to_list()
    weights = np.where(is_np == 1, 1.5, 0.7).astype(np.float64)
    for i, lb in enumerate(libs):
        if lb == "enveda-np-examples":
            weights[i] = 4.0

    dataset = SpectrumFPDataset(train_df, augment=True)
    steps_per_epoch = 1000  # 1000 * 256 = 256k spectra/epoch (~60-75s/epoch on RTX 4050)
    batch_size = 256
    sampler = WeightedRandomSampler(weights, num_samples=steps_per_epoch * batch_size, replacement=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=make_collate_fn(morgan_packed, maccs_packed),
        num_workers=0,
        pin_memory=True,
    )

    # Load Val-Class23 & Candidate DB (excluding non-COCONUT/non-PubChemLite train-only val molecules for honest Class 2 CV)
    val_c23_meta = pl.read_parquet(PROC_DIR / "val_class23_meta.parquet")
    c23_rows = set(val_c23_meta["row_idx"].to_list())
    val_c23_df = (
        pl.scan_parquet(RAW_DIR / "train.parquet")
        .with_row_index("row_idx")
        .filter(pl.col("row_idx").is_in(list(c23_rows)))
        .collect()
        .join(val_c23_meta.select(["row_idx", "molecule_id", "taut_ik14"]), on="row_idx", how="inner")
    )

    cand_meta = pl.read_parquet(CAND_DIR / "candidate_meta.parquet")
    # For honest Class 2 validation: keep external DBs (COCONUT + PubChemLite) + non-val train structs
    keep_cv = ((cand_meta["in_coconut"] == 1) | (cand_meta["in_pubchemlite"] == 1) | (cand_meta["is_val_c23"] == 0)).to_numpy()
    cand_fps = np.load(CAND_DIR / "candidate_fps.npz")
    cv_meta = cand_meta.filter(pl.Series(keep_cv))
    cv_masses = cv_meta["exact_mass"].to_numpy()
    cv_iks = cv_meta["ik14"].to_list()
    cv_smiles = cv_meta["smiles"].to_list()
    cv_morg = cand_fps["morgan_packed"][keep_cv]
    cv_macc = cand_fps["maccs_packed"][keep_cv]
    print(f"Loaded CV Candidate DB: {len(cv_masses):,} structures", flush=True)

    model = SpectrumFPNet(d_model=384, n_heads=6, n_layers=4, dropout=0.1, proj_dim=256).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"SpectrumFPNet parameters: {n_params:,}", flush=True)

    epochs = 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(0.05 * total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_mrr = -1.0
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = bce_sum = clip_sum = 0.0
        n_batches = 0

        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            mask = batch["peak_mask"].to(device, non_blocking=True)
            prec = batch["precursor_mz"].to(device, non_blocking=True)
            nmass = batch["neutral_mass"].to(device, non_blocking=True)
            add_id = batch["adduct_id"].to(device, non_blocking=True)
            mode_id = batch["mode_id"].to(device, non_blocking=True)
            log_ce = batch["log_ce"].to(device, non_blocking=True)
            target_fp = batch["target_fp"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = model(mzs, ints, mask, prec, nmass, add_id, mode_id, log_ce, target_fp=target_fp)
                loss = out["loss"]

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            loss_sum += float(loss.detach())
            bce_sum += float(out["bce_loss"].detach())
            clip_sum += float(out["clip_loss"].detach())
            n_batches += 1
            if n_batches % 250 == 0:
                print(
                    f"  ep {epoch} step {n_batches}/{steps_per_epoch} "
                    f"loss={loss_sum/n_batches:.4f} ({time.perf_counter()-ep_t0:.1f}s)",
                    flush=True,
                )

        ep_dt = time.perf_counter() - ep_t0
        val_metrics = evaluate_class2_fast(
            model, val_c23_df, cv_masses, cv_iks, cv_smiles, cv_morg, cv_macc, device, tol_ppm=25.0
        )
        row = {
            "epoch": epoch,
            "train_loss": round(loss_sum / n_batches, 4),
            "train_bce": round(bce_sum / n_batches, 4),
            "train_clip": round(clip_sum / n_batches, 4),
            "epoch_sec": round(ep_dt, 1),
            **{k: round(v, 4) for k, v in val_metrics.items()},
        }
        history.append(row)
        print(f"Epoch {epoch:02d}/{epochs} | {json.dumps(row)}", flush=True)

        ckpt = {
            "model_state": model.state_dict(),
            "config": {"d_model": 384, "n_heads": 6, "n_layers": 4, "dropout": 0.1, "proj_dim": 256},
            "metrics": row,
        }
        torch.save(ckpt, MODEL_DIR / "fp_net_last.pt")
        if row["val_in_db_mrr@25"] > best_mrr:
            best_mrr = row["val_in_db_mrr@25"]
            torch.save(ckpt, MODEL_DIR / "fp_net_best.pt")

    total_min = (time.perf_counter() - t_start) / 60.0
    print(f"Finished SpectrumFPNet training in {total_min:.1f} min. Best Val-Class2 (in DB) MRR@25 = {best_mrr:.4f}", flush=True)
    (PROC_DIR / "stage2_training_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
