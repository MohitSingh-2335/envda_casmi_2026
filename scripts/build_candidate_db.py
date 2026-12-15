"""Build unified, mass-sorted Class 2 candidate structure DB (COCONUT + PubChemLite + Train)."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fp_model import compute_mol_fp_and_maccs

EXT_DIR = ROOT / "data" / "external"
PROC_DIR = ROOT / "data" / "processed"
OUT_DIR = ROOT / "artifacts" / "candidate_db"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _fp_worker(batch: list[tuple[int, str]]) -> list[tuple[int, bytes, bytes]]:
    out = []
    for idx, smi in batch:
        res = compute_mol_fp_and_maccs(smi)
        if res is not None:
            out.append((idx, res[0].tobytes(), res[1].tobytes()))
    return out


def main() -> None:
    t0 = time.perf_counter()

    # 1. Load train unique structs (with exact mass + ik14)
    train_structs = pl.read_parquet(PROC_DIR / "train_unique_structs.parquet").select([
        pl.col("taut_ik14").alias("ik14"),
        pl.col("normalized_smiles").alias("smiles"),
        pl.col("exact_mass").cast(pl.Float64).alias("exact_mass"),
        pl.lit(1, dtype=pl.Int8).alias("in_train"),
    ]).filter(pl.col("exact_mass").is_between(100.0, 1250.0))

    # 2. Load COCONUT Dec 2026
    coco = (
        pl.scan_csv(EXT_DIR / "coconut_csv_lite-12-2026.csv")
        .select([
            pl.col("standard_inchi_key").cast(pl.Utf8).str.slice(0, 14).alias("ik14"),
            pl.col("canonical_smiles").cast(pl.Utf8).alias("smiles"),
            pl.col("exact_molecular_weight").cast(pl.Float64).alias("exact_mass"),
        ])
        .drop_nulls()
        .filter((pl.col("ik14").str.len_chars() == 14) & pl.col("exact_mass").is_between(100.0, 1250.0))
        .unique(subset=["ik14"], keep="first")
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("in_coconut"))
        .collect()
    )
    print(f"COCONUT filtered (100-1250 Da): {len(coco):,}", flush=True)

    # 3. Load PubChemLite
    pc = (
        pl.scan_csv(EXT_DIR / "PubChemLite_exposomics_20261127.csv", ignore_errors=True)
        .select([
            pl.col("InChIKey").cast(pl.Utf8).str.slice(0, 14).alias("ik14"),
            pl.col("SMILES").cast(pl.Utf8).alias("smiles"),
            pl.col("MonoisotopicMass").cast(pl.Float64).alias("exact_mass"),
        ])
        .drop_nulls()
        .filter((pl.col("ik14").str.len_chars() == 14) & pl.col("exact_mass").is_between(100.0, 1250.0))
        .unique(subset=["ik14"], keep="first")
        .with_columns(pl.lit(1, dtype=pl.Int8).alias("in_pubchemlite"))
        .collect()
    )
    print(f"PubChemLite filtered (100-1250 Da): {len(pc):,}", flush=True)

    # 4. Outer-merge by ik14 (priority for SMILES: COCONUT -> PubChemLite -> Train)
    merged = (
        coco.rename({"smiles": "s_coco", "exact_mass": "m_coco"})
        .join(pc.rename({"smiles": "s_pc", "exact_mass": "m_pc"}), on="ik14", how="full", coalesce=True)
        .join(
            train_structs.unique(subset=["ik14"], keep="first").rename({"smiles": "s_tr", "exact_mass": "m_tr"}),
            on="ik14",
            how="full",
            coalesce=True,
        )
        .with_columns([
            pl.coalesce(["s_coco", "s_pc", "s_tr"]).alias("smiles"),
            pl.coalesce(["m_coco", "m_pc", "m_tr"]).alias("exact_mass"),
            pl.col("in_coconut").fill_null(0),
            pl.col("in_pubchemlite").fill_null(0),
            pl.col("in_train").fill_null(0),
        ])
        .select(["ik14", "smiles", "exact_mass", "in_coconut", "in_pubchemlite", "in_train"])
        .drop_nulls()
    )

    val_excl = set(pl.read_parquet(PROC_DIR / "val_class23_excluded_ik14.parquet")["taut_ik14"].to_list())
    merged = merged.with_columns(
        pl.col("ik14").is_in(list(val_excl)).cast(pl.Int8).alias("is_val_c23")
    ).sort("exact_mass")

    print(f"Merged unique structures: {len(merged):,} (Val-Class23 present: {int(merged['is_val_c23'].sum())})", flush=True)

    # 5. Reuse precomputed FPs from train_corpus_fps.npz where SMILES match, compute the rest in parallel
    cached_npz = np.load(PROC_DIR / "train_corpus_fps.npz", allow_pickle=True)
    cached_smi = cached_npz["smiles"].tolist()
    cached_morg = cached_npz["morgan_packed"]
    cached_macc = cached_npz["maccs_packed"]
    fp_cache = {s: (cached_morg[i].tobytes(), cached_macc[i].tobytes()) for i, s in enumerate(cached_smi)}

    n_total = len(merged)
    smiles_list = merged["smiles"].to_list()
    morgan_out = np.zeros((n_total, 256), dtype=np.uint8)
    maccs_out = np.zeros((n_total, 21), dtype=np.uint8)
    valid_mask = np.ones(n_total, dtype=bool)

    todo: list[tuple[int, str]] = []
    reused = 0
    for idx, smi in enumerate(smiles_list):
        hit = fp_cache.get(smi)
        if hit is not None:
            morgan_out[idx] = np.frombuffer(hit[0], dtype=np.uint8)
            maccs_out[idx] = np.frombuffer(hit[1], dtype=np.uint8)
            reused += 1
        else:
            todo.append((idx, smi))

    print(f"Reused {reused:,} cached FPs; computing {len(todo):,} remaining FPs across 10 workers...", flush=True)
    if todo:
        n_workers = 10
        chunks = [todo[i::n_workers] for i in range(n_workers)]
        done_ids = set()
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for res in pool.map(_fp_worker, chunks):
                for idx, bmorg, bmacc in res:
                    morgan_out[idx] = np.frombuffer(bmorg, dtype=np.uint8)
                    maccs_out[idx] = np.frombuffer(bmacc, dtype=np.uint8)
                    done_ids.add(idx)
        for idx, _ in todo:
            if idx not in done_ids:
                valid_mask[idx] = False

    if not np.all(valid_mask):
        print(f"Dropping {int((~valid_mask).sum()):,} unparseable candidate SMILES", flush=True)
        merged = merged.filter(pl.Series(valid_mask))
        morgan_out = morgan_out[valid_mask]
        maccs_out = maccs_out[valid_mask]

    merged.write_parquet(OUT_DIR / "candidate_meta.parquet")
    np.savez_compressed(
        OUT_DIR / "candidate_fps.npz",
        morgan_packed=morgan_out,
        maccs_packed=maccs_out,
    )
    print(f"Saved candidate DB ({len(merged):,} structures) to artifacts/candidate_db/ in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
