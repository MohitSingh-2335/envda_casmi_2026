"""Train Stage 3 DeNovoSpectrum2Smiles Transformer (mass/adduct-conditioned) on RTX 4050."""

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

from src.chemistry import canonicalize_smiles, exact_neutral_mass, infer_neutral_mass, smiles_to_inchikey14
from src.denovo import DeNovoSpectrum2Smiles, SmilesRegexTokenizer
from src.fp_model import encode_adduct_id, extract_collision_energy_scalar
from src.metrics import evaluate_mrr_at_k
from src.spectra import clean_spectrum

PROC_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "artifacts" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class DeNovoDataset(Dataset):
    def __init__(self, df: pl.DataFrame, tok_by_smiles: dict[str, list[int]], augment: bool = True):
        self.mzs = [np.asarray(x, dtype=np.float32) for x in df["clean_mzs"].to_list()]
        self.ints = [np.asarray(x, dtype=np.float32) for x in df["clean_ints"].to_list()]
        self.adduct_id = df["adduct_id"].to_numpy().astype(np.int64)
        self.mode_id = df["mode_id"].to_numpy().astype(np.int64)
        self.log_ce = df["log_ce"].to_numpy().astype(np.float32)
        self.prec_mz = df["precursor_mz"].to_numpy().astype(np.float32)
        self.nmass = df["neutral_mass"].to_numpy().astype(np.float32)
        self.smiles_ids = [np.asarray(tok_by_smiles[s], dtype=np.int64) for s in df["normalized_smiles"].to_list()]
        self.augment = augment

    def __len__(self) -> int:
        return len(self.smiles_ids)

    def __getitem__(self, idx: int):
        mz = self.mzs[idx][:64]
        inten = self.ints[idx][:64]
        nmass = float(self.nmass[idx])
        pmz = float(self.prec_mz[idx])
        if self.augment and len(mz) > 5:
            keep = np.random.random(len(mz)) > 0.08
            if np.sum(keep) >= 4:
                mz = mz[keep]
                inten = inten[keep]
            jitter = np.exp(np.random.normal(0.0, 0.15, size=len(inten))).astype(np.float32)
            inten = inten * jitter
            norm = float(np.linalg.norm(inten))
            if norm > 0.0:
                inten = inten / norm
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
            self.smiles_ids[idx],
        )


def make_collate_fn(pad_id: int):
    def collate(batch):
        bsz = len(batch)
        max_p = max(len(x[0]) for x in batch)
        max_s = max(len(x[7]) for x in batch)

        mzs = np.zeros((bsz, max_p), dtype=np.float32)
        ints = np.zeros((bsz, max_p), dtype=np.float32)
        mask = np.zeros((bsz, max_p), dtype=np.float32)
        sids = np.full((bsz, max_s), pad_id, dtype=np.int64)

        prec = np.empty(bsz, dtype=np.float32)
        nmass = np.empty(bsz, dtype=np.float32)
        add_id = np.empty(bsz, dtype=np.int64)
        mode_id = np.empty(bsz, dtype=np.int64)
        log_ce = np.empty(bsz, dtype=np.float32)

        for i, (mz, inten, pmz, nm, aid, mid, lce, sid) in enumerate(batch):
            n = len(mz)
            mzs[i, :n] = mz
            ints[i, :n] = inten
            mask[i, :n] = 1.0
            prec[i] = pmz
            nmass[i] = nm
            add_id[i] = aid
            mode_id[i] = mid
            log_ce[i] = lce
            sids[i, : len(sid)] = sid

        return {
            "mzs": torch.from_numpy(mzs),
            "intensities": torch.from_numpy(ints),
            "peak_mask": torch.from_numpy(mask),
            "precursor_mz": torch.from_numpy(prec),
            "neutral_mass": torch.from_numpy(nmass),
            "adduct_id": torch.from_numpy(add_id),
            "mode_id": torch.from_numpy(mode_id),
            "log_ce": torch.from_numpy(log_ce),
            "smiles_ids": torch.from_numpy(sids),
        }

    return collate


@torch.inference_mode()
def evaluate_denovo(
    model: DeNovoSpectrum2Smiles,
    tokenizer: SmilesRegexTokenizer,
    val_df: pl.DataFrame,
    device: torch.device,
    n_samples: int = 12,
) -> dict[str, float]:
    model.eval()
    # Evaluate on 1 representative spectrum per molecule across first 80 Val-Class23 molecules
    sub_df = val_df.unique(subset=["molecule_id"], keep="first").head(80)
    truth = dict(zip(sub_df["molecule_id"].to_list(), sub_df["taut_ik14"].to_list()))

    preds_by_mol: dict[str, list[str]] = defaultdict(list)
    valid_cnt = 0
    total_cnt = 0
    mass_ok_cnt = 0

    bsz = 16
    rows = list(sub_df.iter_rows(named=True))
    for start in range(0, len(rows), bsz):
        chunk = rows[start : start + bsz]
        cleaned = []
        for r in chunk:
            cm, ci = clean_spectrum(
                r["ms2_mzs"], r["ms2_normalized_intensities"], precursor_mz=float(r["precursor_mz"]),
                min_rel_intensity=0.005, max_peaks=64,
            )
            nm = infer_neutral_mass(float(r["precursor_mz"]), r["adduct"]) or float(r["precursor_mz"])
            cleaned.append((cm, ci, float(r["precursor_mz"]), float(nm), encode_adduct_id(r["adduct"]),
                            0 if r["ionization_mode"] == "positive" else 1,
                            float(np.log1p(extract_collision_energy_scalar(r["collision_energy_ev"])))))

        max_p = max((len(x[0]) for x in cleaned), default=1)
        n = len(cleaned)
        mzs_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        ints_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        mask_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        for i, (cm, ci, *_r) in enumerate(cleaned):
            if len(cm) > 0:
                mzs_t[i, : len(cm)] = torch.from_numpy(cm)
                ints_t[i, : len(ci)] = torch.from_numpy(ci)
                mask_t[i, : len(cm)] = 1.0
        prec_t = torch.tensor([x[2] for x in cleaned], dtype=torch.float32, device=device)
        nm_t = torch.tensor([x[3] for x in cleaned], dtype=torch.float32, device=device)
        add_t = torch.tensor([x[4] for x in cleaned], dtype=torch.long, device=device)
        mode_t = torch.tensor([x[5] for x in cleaned], dtype=torch.long, device=device)
        ce_t = torch.tensor([x[6] for x in cleaned], dtype=torch.float32, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            seqs, lps = model.generate(
                mzs_t, ints_t, mask_t, prec_t, nm_t, add_t, mode_t, ce_t,
                n_samples=n_samples, max_new_tokens=110, temperature=0.85, top_k=24,
            )

        seqs_np = seqs.cpu().numpy()
        lps_np = lps.cpu().numpy()
        for idx, r in enumerate(chunk):
            mid = r["molecule_id"]
            q_mass = cleaned[idx][3]
            scored: list[tuple[float, str]] = []
            for s_i in range(n_samples):
                total_cnt += 1
                raw_smi = tokenizer.decode(seqs_np[idx, s_i].tolist())
                canon = canonicalize_smiles(raw_smi)
                if canon is None:
                    continue
                valid_cnt += 1
                gm = exact_neutral_mass(canon) or 0.0
                dm = abs(gm - q_mass)
                if dm <= 0.1:
                    mass_ok_cnt += 1
                # Prefer close neutral mass + logprob
                sc = float(lps_np[idx, s_i]) - 4.0 * min(dm, 20.0)
                scored.append((sc, canon))
            scored.sort(key=lambda x: x[0], reverse=True)
            preds_by_mol[mid] = [s for _, s in scored]

    mrr = evaluate_mrr_at_k(preds_by_mol, truth, k=25)
    return {
        "val_c3_mrr@25": mrr["mrr@25"],
        "val_c3_top25": mrr["top25_acc"],
        "valid_frac": valid_cnt / max(total_cnt, 1),
        "mass_le_0.1da_frac": mass_ok_cnt / max(total_cnt, 1),
    }


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DeNovoSpectrum2Smiles on {device}", flush=True)

    train_df = pl.read_parquet(PROC_DIR / "train_corpus.parquet")
    # Filter to SMILES length <= 120 chars for efficient decoder training
    train_df = train_df.filter(pl.col("normalized_smiles").str.len_chars() <= 120)

    unique_smi = train_df["normalized_smiles"].unique().to_list()
    tokenizer = SmilesRegexTokenizer.fit(unique_smi, min_freq=5)
    tok_by_smiles = {}
    keep_smi = set()
    for s in unique_smi:
        enc = tokenizer.encode(s)
        if len(enc) <= 130 and tokenizer.unk_id not in enc:
            tok_by_smiles[s] = enc
            keep_smi.add(s)

    train_df = train_df.filter(pl.col("normalized_smiles").is_in(list(keep_smi)))
    print(f"DeNovo train spectra: {len(train_df):,}, vocab_size={len(tokenizer.itos)}", flush=True)

    is_np = train_df["is_np"].to_numpy()
    libs = train_df["ingest_lib"].to_list()
    weights = np.where(is_np == 1, 1.5, 0.7).astype(np.float64)
    for i, lb in enumerate(libs):
        if lb == "enveda-np-examples":
            weights[i] = 4.0

    dataset = DeNovoDataset(train_df, tok_by_smiles, augment=True)
    steps_per_epoch = 1200
    batch_size = 192
    sampler = WeightedRandomSampler(weights, num_samples=steps_per_epoch * batch_size, replacement=True)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        collate_fn=make_collate_fn(tokenizer.pad_id),
        num_workers=0,
        pin_memory=True,
    )

    val_c23_meta = pl.read_parquet(PROC_DIR / "val_class23_meta.parquet")
    c23_rows = set(val_c23_meta["row_idx"].to_list())
    val_c23_df = (
        pl.scan_parquet(RAW_DIR / "train.parquet")
        .with_row_index("row_idx")
        .filter(pl.col("row_idx").is_in(list(c23_rows)))
        .collect()
        .join(val_c23_meta.select(["row_idx", "molecule_id", "taut_ik14"]), on="row_idx", how="inner")
    )

    model = DeNovoSpectrum2Smiles(
        vocab_size=len(tokenizer.itos),
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        d_model=384,
        n_heads=6,
        n_enc_layers=4,
        n_dec_layers=4,
        dropout=0.1,
        max_smiles_len=160,
    ).to(device)
    print(f"DeNovo params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    epochs = 8
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)
    total_steps = epochs * steps_per_epoch
    warmup = int(0.05 * total_steps)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    history = []
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0

        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = model(
                    batch["mzs"].to(device, non_blocking=True),
                    batch["intensities"].to(device, non_blocking=True),
                    batch["peak_mask"].to(device, non_blocking=True),
                    batch["precursor_mz"].to(device, non_blocking=True),
                    batch["neutral_mass"].to(device, non_blocking=True),
                    batch["adduct_id"].to(device, non_blocking=True),
                    batch["mode_id"].to(device, non_blocking=True),
                    batch["log_ce"].to(device, non_blocking=True),
                    batch["smiles_ids"].to(device, non_blocking=True),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.detach())
            n_batches += 1
            if n_batches % 300 == 0:
                print(
                    f"  ep {epoch} step {n_batches}/{steps_per_epoch} "
                    f"loss={loss_sum/n_batches:.4f} ({time.perf_counter()-ep_t0:.1f}s)",
                    flush=True,
                )

        ep_dt = time.perf_counter() - ep_t0
        row = {"epoch": epoch, "train_loss": round(loss_sum / n_batches, 4), "epoch_sec": round(ep_dt, 1)}
        if epoch in (2, 4, 6, 8):
            ev = evaluate_denovo(model, tokenizer, val_c23_df, device, n_samples=10)
            row.update({k: round(v, 4) for k, v in ev.items()})
        history.append(row)
        print(f"Epoch {epoch:02d}/{epochs} | {json.dumps(row)}", flush=True)

        ckpt = {
            "model_state": model.state_dict(),
            "tokenizer": tokenizer.state_dict(),
            "config": {"d_model": 384, "n_heads": 6, "n_enc_layers": 4, "n_dec_layers": 4, "max_smiles_len": 160},
            "metrics": row,
        }
        torch.save(ckpt, MODEL_DIR / "denovo_last.pt")
        score = row.get("val_c3_mrr@25", 0.0) + 0.01 * row.get("mass_le_0.1da_frac", 0.0)
        if score >= best_score and "valid_frac" in row:
            best_score = score
            torch.save(ckpt, MODEL_DIR / "denovo_best.pt")

    print(f"Finished DeNovo training in {(time.perf_counter() - t_start)/60.0:.1f} min", flush=True)
    (PROC_DIR / "stage3_training_history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
