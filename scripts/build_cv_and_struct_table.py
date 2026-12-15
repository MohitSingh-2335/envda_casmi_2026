"""Build fast structure table and leak-free Class 1 / Class 2 / Class 3 CV splits."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.chemistry import ADDUCT_DELTAS, smiles_to_inchikey14

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)


def _compute_fast_mass_chunk(smiles_list: list[str]) -> list[tuple[str, float]]:
    out = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        mass = float(rdMolDescriptors.CalcExactMolWt(mol)) if mol is not None else 0.0
        out.append((smi, mass))
    return out


def main() -> None:
    train_path = RAW_DIR / "train.parquet"
    meta = pl.read_parquet(
        train_path,
        columns=[
            "ingest_lib",
            "normalized_smiles",
            "inchikey14",
            "adduct",
            "precursor_mz",
            "precursor_error_ppm",
            "num_peaks",
        ],
    ).with_row_index("row_idx")

    # Compute exact neutral mass for the 277k unique SMILES (ultra-fast, <10s across 8 workers)
    struct_base = meta.select(["normalized_smiles", "inchikey14"]).unique(subset=["normalized_smiles"])
    unique_smiles = struct_base["normalized_smiles"].to_list()
    print(f"Computing exact mass for {len(unique_smiles):,} unique SMILES...", flush=True)

    n_workers = 8
    chunks = [unique_smiles[i::n_workers] for i in range(n_workers)]
    mass_rows = []
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for res in pool.map(_compute_fast_mass_chunk, chunks):
            mass_rows.extend(res)

    mass_df = pl.DataFrame(mass_rows, schema=["normalized_smiles", "exact_mass"], orient="row")
    struct_df = struct_base.join(mass_df, on="normalized_smiles", how="left").filter(pl.col("exact_mass") > 0.0)

    lib_flags = (
        meta.group_by("normalized_smiles")
        .agg(
            (pl.col("ingest_lib") == "enveda-180").any().alias("in_enveda_180"),
            (pl.col("ingest_lib") == "enveda-np-examples").any().alias("in_enveda_np"),
            pl.col("ingest_lib").is_in(["riken", "gnps", "massbank", "mona", "pluskal_ms2", "msdial"]).any().alias("in_np_libs"),
            pl.len().alias("n_spectra"),
        )
    )
    struct_df = struct_df.join(lib_flags, on="normalized_smiles", how="left")
    struct_df = struct_df.rename({"inchikey14": "taut_ik14"})
    struct_df.write_parquet(PROC_DIR / "train_unique_structs.parquet")
    print(f"Saved train_unique_structs.parquet: {len(struct_df):,} rows, {struct_df['taut_ik14'].n_unique():,} unique ik14", flush=True)

    # Join exact_mass onto metadata; use raw inchikey14 for ultra-fast grouping + verify tautomer safety on val
    meta_taut = meta.join(struct_df.select(["normalized_smiles", "exact_mass"]), on="normalized_smiles", how="left")

    rng = np.random.default_rng(42)
    enveda_np_iks = sorted(
        meta_taut.filter(pl.col("ingest_lib") == "enveda-np-examples")["inchikey14"].unique().to_list()
    )
    rng.shuffle(enveda_np_iks)
    val_c1_iks = sorted(enveda_np_iks[:125])
    val_c23_enveda_iks = sorted(enveda_np_iks[125:])

    test_adducts = list(ADDUCT_DELTAS.keys())
    np_candidates = (
        meta_taut.filter(
            pl.col("ingest_lib").is_in(["riken", "gnps", "massbank", "pluskal_ms2"])
            & pl.col("adduct").is_in(test_adducts)
            & pl.col("precursor_error_ppm").is_not_null()
            & (pl.col("precursor_error_ppm").abs() <= 15.0)
            & (pl.col("num_peaks") >= 6)
            & (pl.col("exact_mass").is_between(155.0, 1160.0))
            & (~pl.col("inchikey14").is_in(enveda_np_iks))
        )
        .group_by("inchikey14")
        .agg(pl.len().alias("n_spec"))
        .filter(pl.col("n_spec").is_between(1, 12))
    )
    enveda180_iks = set(meta_taut.filter(pl.col("ingest_lib") == "enveda-180")["inchikey14"].unique().to_list())
    np_pool = sorted([ik for ik in np_candidates["inchikey14"].to_list() if ik not in enveda180_iks])
    rng.shuffle(np_pool)
    val_c23_np_iks = sorted(np_pool[:375])

    val_c23_all_iks = set(val_c23_enveda_iks) | set(val_c23_np_iks)
    assert len(set(val_c1_iks) & val_c23_all_iks) == 0

    # Compute exact tautomer-canonicalized InChIKey14 for the 625 validation structures (takes ~1s)
    val_c1_rows = (
        meta_taut.filter((pl.col("ingest_lib") == "enveda-np-examples") & pl.col("inchikey14").is_in(val_c1_iks))
        .select(["row_idx", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ingest_lib"])
        .with_columns(pl.col("inchikey14").alias("molecule_id"), pl.lit("class1_enveda_np").alias("split_group"))
    )
    c23_env_rows = (
        meta_taut.filter((pl.col("ingest_lib") == "enveda-np-examples") & pl.col("inchikey14").is_in(val_c23_enveda_iks))
        .select(["row_idx", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ingest_lib"])
        .with_columns(pl.col("inchikey14").alias("molecule_id"), pl.lit("class23_enveda_np").alias("split_group"))
    )
    c23_np_rows = (
        meta_taut.filter(
            pl.col("ingest_lib").is_in(["riken", "gnps", "massbank", "pluskal_ms2"])
            & pl.col("adduct").is_in(test_adducts)
            & pl.col("precursor_error_ppm").is_not_null()
            & (pl.col("precursor_error_ppm").abs() <= 15.0)
            & (pl.col("num_peaks") >= 6)
            & pl.col("inchikey14").is_in(val_c23_np_iks)
        )
        .select(["row_idx", "inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ingest_lib"])
        .with_columns(pl.col("inchikey14").alias("molecule_id"), pl.lit("class23_other_np").alias("split_group"))
    )
    val_c23_rows = pl.concat([c23_env_rows, c23_np_rows])

    # Add taut_ik14 column cleanly for evaluation
    c1_taut = [smiles_to_inchikey14(s, tautomer_canon=True) or ik for s, ik in zip(val_c1_rows["normalized_smiles"].to_list(), val_c1_rows["inchikey14"].to_list())]
    c23_taut = [smiles_to_inchikey14(s, tautomer_canon=True) or ik for s, ik in zip(val_c23_rows["normalized_smiles"].to_list(), val_c23_rows["inchikey14"].to_list())]

    val_c1_rows = val_c1_rows.with_columns(pl.Series("taut_ik14", c1_taut))
    val_c23_rows = val_c23_rows.with_columns(pl.Series("taut_ik14", c23_taut))

    val_c1_rows.write_parquet(PROC_DIR / "val_class1_meta.parquet")
    val_c23_rows.write_parquet(PROC_DIR / "val_class23_meta.parquet")

    # Exclude both raw inchikey14 and taut_ik14 of val_class23 from training/reference
    all_excl = sorted(val_c23_all_iks | set(c23_taut))
    pl.DataFrame({"taut_ik14": all_excl}).write_parquet(PROC_DIR / "val_class23_excluded_ik14.parquet")

    cv_summary = {
        "val_class1_molecules": int(val_c1_rows["molecule_id"].n_unique()),
        "val_class1_spectra": int(len(val_c1_rows)),
        "val_class23_molecules": int(val_c23_rows["molecule_id"].n_unique()),
        "val_class23_enveda_molecules": int(c23_env_rows["molecule_id"].n_unique()),
        "val_class23_other_np_molecules": int(c23_np_rows["molecule_id"].n_unique()),
        "val_class23_spectra": int(len(val_c23_rows)),
        "excluded_spectra_total": int(meta_taut.filter(pl.col("inchikey14").is_in(all_excl)).height),
    }
    (PROC_DIR / "cv_summary.json").write_text(json.dumps(cv_summary, indent=2))
    print("CV Summary:", json.dumps(cv_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
