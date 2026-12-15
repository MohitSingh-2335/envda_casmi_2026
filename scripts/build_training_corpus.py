"""Build clean, deduplicated, high-diversity training corpus and precomputed molecular FPs."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chemistry import ADDUCT_DELTAS, exact_neutral_mass
from src.fp_model import compute_mol_fp_and_maccs, encode_adduct_id, extract_collision_energy_scalar
from src.spectra import clean_spectrum

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"


def _compute_fp_chunk(smiles_list: list[str]) -> list[tuple[str, bytes, bytes]]:
    out = []
    for smi in smiles_list:
        res = compute_mol_fp_and_maccs(smi)
        if res is not None:
            out.append((smi, res[0].tobytes(), res[1].tobytes()))
    return out


def main() -> None:
    t0 = time.perf_counter()
    train_path = RAW_DIR / "train.parquet"
    val_c1_rows = set(pl.read_parquet(PROC_DIR / "val_class1_meta.parquet")["row_idx"].to_list())
    val_c23_excluded = set(pl.read_parquet(PROC_DIR / "val_class23_excluded_ik14.parquet")["taut_ik14"].to_list())
    test_adducts = list(ADDUCT_DELTAS.keys())

    print("Scanning train.parquet metadata for clean training selection...", flush=True)
    meta = (
        pl.scan_parquet(train_path)
        .with_row_index("row_idx")
        .select([
            "row_idx",
            "ingest_lib",
            "normalized_smiles",
            "inchikey14",
            "adduct",
            "ionization_mode",
            "precursor_mz",
            "precursor_error_ppm",
            "num_peaks",
            "collision_energy_ev",
        ])
        .filter(
            pl.col("adduct").is_in(test_adducts)
            & pl.col("precursor_error_ppm").is_not_null()
            & (pl.col("precursor_error_ppm").abs() <= 25.0)
            & (pl.col("num_peaks") >= 5)
            & (~pl.col("inchikey14").is_in(list(val_c23_excluded)))
            & (~pl.col("row_idx").is_in(list(val_c1_rows)))
        )
        .collect()
    )
    print(f"Eligible clean spectra after leak removal: {len(meta):,}", flush=True)

    # Stratified sample: up to 6 spectra/inchikey14 from NP/bioactive libs + up to 2 spectra/inchikey14 from enveda-180
    np_meta = meta.filter(pl.col("ingest_lib") != "enveda-180")
    env180_meta = meta.filter(pl.col("ingest_lib") == "enveda-180")

    # Shuffle deterministically before taking per-group head so diverse CEs & adducts are picked
    np_sampled = (
        np_meta.sample(fraction=1.0, shuffle=True, seed=42)
        .group_by("inchikey14", maintain_order=False)
        .head(6)
    )
    env_sampled = (
        env180_meta.sample(fraction=1.0, shuffle=True, seed=42)
        .group_by("inchikey14", maintain_order=False)
        .head(2)
    )
    selected_meta = pl.concat([np_sampled, env_sampled])
    selected_row_ids = set(selected_meta["row_idx"].to_list())
    print(
        f"Selected training corpus: {len(selected_meta):,} spectra "
        f"({len(np_sampled):,} NP/public + {len(env_sampled):,} enveda-180), "
        f"covering {selected_meta['inchikey14'].n_unique():,} unique structures",
        flush=True,
    )

    # Precompute Morgan-2048 & MACCS-167 for unique SMILES in corpus
    unique_smiles = sorted(selected_meta["normalized_smiles"].unique().to_list())
    print(f"Computing fingerprints for {len(unique_smiles):,} unique training SMILES...", flush=True)
    n_workers = 8
    chunks = [unique_smiles[i::n_workers] for i in range(n_workers)]
    fp_records: dict[str, tuple[bytes, bytes]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_compute_fp_chunk, chunks):
            for smi, bmorg, bmacc in res:
                fp_records[smi] = (bmorg, bmacc)

    valid_smiles = sorted(fp_records.keys())
    smi_to_idx = {s: i for i, s in enumerate(valid_smiles)}
    morgan_arr = np.vstack([np.frombuffer(fp_records[s][0], dtype=np.uint8) for s in valid_smiles])
    maccs_arr = np.vstack([np.frombuffer(fp_records[s][1], dtype=np.uint8) for s in valid_smiles])
    exact_masses = np.array([exact_neutral_mass(s) or 0.0 for s in valid_smiles], dtype=np.float32)

    np.savez_compressed(
        PROC_DIR / "train_corpus_fps.npz",
        smiles=np.array(valid_smiles, dtype=object),
        exact_masses=exact_masses,
        morgan_packed=morgan_arr,
        maccs_packed=maccs_arr,
    )
    print(f"Saved train_corpus_fps.npz ({len(valid_smiles):,} structures) in {time.perf_counter() - t0:.1f}s", flush=True)

    # Materialize selected full rows and pre-clean spectra (max_peaks=96)
    print("Cleaning and packing selected spectra...", flush=True)
    full_df = (
        pl.scan_parquet(train_path)
        .with_row_index("row_idx")
        .filter(pl.col("row_idx").is_in(list(selected_row_ids)))
        .select([
            "row_idx",
            "ingest_lib",
            "normalized_smiles",
            "inchikey14",
            "adduct",
            "ionization_mode",
            "precursor_mz",
            "collision_energy_ev",
            "ms2_mzs",
            "ms2_normalized_intensities",
        ])
        .collect()
    )

    mzs_clean, ints_clean, struct_indices, adduct_ids, mode_ids, log_ces, nmasses, is_np = (
        [], [], [], [], [], [], [], []
    )
    keep_rows = []
    for i, row in enumerate(full_df.iter_rows(named=True)):
        s_idx = smi_to_idx.get(row["normalized_smiles"])
        if s_idx is None:
            keep_rows.append(False)
            continue
        cm, ci = clean_spectrum(
            row["ms2_mzs"],
            row["ms2_normalized_intensities"],
            precursor_mz=float(row["precursor_mz"]),
            min_rel_intensity=0.005,
            max_peaks=96,
            remove_precursor_peak=False,
        )
        if len(cm) < 3:
            keep_rows.append(False)
            continue
        keep_rows.append(True)
        mzs_clean.append(cm.tolist())
        ints_clean.append(ci.tolist())
        struct_indices.append(s_idx)
        adduct_ids.append(encode_adduct_id(row["adduct"]))
        mode_ids.append(0 if row["ionization_mode"] == "positive" else 1)
        ce = extract_collision_energy_scalar(row["collision_energy_ev"])
        log_ces.append(float(np.log1p(ce)))
        nmasses.append(float(exact_masses[s_idx]))
        is_np.append(0 if row["ingest_lib"] == "enveda-180" else 1)

    out_df = full_df.filter(pl.Series(keep_rows)).select([
        "row_idx",
        "ingest_lib",
        "normalized_smiles",
        "inchikey14",
        "adduct",
        "precursor_mz",
    ]).with_columns(
        pl.Series("clean_mzs", mzs_clean),
        pl.Series("clean_ints", ints_clean),
        pl.Series("struct_idx", struct_indices, dtype=pl.Int32),
        pl.Series("adduct_id", adduct_ids, dtype=pl.Int8),
        pl.Series("mode_id", mode_ids, dtype=pl.Int8),
        pl.Series("log_ce", log_ces, dtype=pl.Float32),
        pl.Series("neutral_mass", nmasses, dtype=pl.Float32),
        pl.Series("is_np", is_np, dtype=pl.Int8),
    )
    out_df.write_parquet(PROC_DIR / "train_corpus.parquet")
    print(f"Saved train_corpus.parquet ({len(out_df):,} rows) in {time.perf_counter() - t0:.1f}s total", flush=True)


if __name__ == "__main__":
    main()
