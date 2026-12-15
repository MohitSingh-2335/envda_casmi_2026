"""Download PubChemLite CSV, inspect overlap with COCONUT & Val-Class23, and test DreaMS bf16 speed."""

import sys
import time
from pathlib import Path

import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.download_stage2_assets import download_file

EXT_DIR = ROOT / "data" / "external"
PUBCHEMLITE_URL = "https://zenodo.org/api/records/24777699/files/PubChemLite_exposomics_20261127.csv/content"
PUBCHEMLITE_CSV = EXT_DIR / "PubChemLite_exposomics_20261127.csv"


def main() -> None:
    download_file(PUBCHEMLITE_URL, PUBCHEMLITE_CSV)
    pc_head = pl.read_csv(PUBCHEMLITE_CSV, n_rows=3, ignore_errors=True)
    print("PubChemLite columns:", pc_head.columns, flush=True)

    # Find InChIKey and SMILES columns
    ik_col = next(c for c in pc_head.columns if "inchikey" in c.lower())
    smi_col = next(c for c in pc_head.columns if "smiles" in c.lower())
    print(f"Using PubChemLite cols: ik={ik_col}, smi={smi_col}", flush=True)

    pc_iks = set(
        pl.scan_csv(PUBCHEMLITE_CSV, ignore_errors=True)
        .select(pl.col(ik_col).cast(pl.Utf8).str.slice(0, 14).alias("ik14"))
        .drop_nulls()
        .unique()
        .collect()["ik14"]
        .to_list()
    )
    coco_iks = set(
        pl.scan_csv(EXT_DIR / "coconut_csv_lite-12-2026.csv")
        .select(pl.col("standard_inchi_key").cast(pl.Utf8).str.slice(0, 14).alias("ik14"))
        .drop_nulls()
        .unique()
        .collect()["ik14"]
        .to_list()
    )

    val_c23 = pl.read_parquet(ROOT / "data" / "processed" / "val_class23_meta.parquet")
    val_iks = set(val_c23["inchikey14"].unique().to_list())
    union_iks = coco_iks | pc_iks
    print(f"COCONUT unique ik14: {len(coco_iks):,}", flush=True)
    print(f"PubChemLite unique ik14: {len(pc_iks):,}", flush=True)
    print(f"Union unique ik14: {len(union_iks):,}", flush=True)
    print(f"Val-Class23 overlap: COCONUT={len(val_iks & coco_iks)}/500, PubChemLite={len(val_iks & pc_iks)}/500, Union={len(val_iks & union_iks)}/500", flush=True)

    # Also test DreaMS bf16 batch_size=256 speed + check _normalize_spec behavior
    m = torch.jit.load(str(EXT_DIR / "dreams" / "DreaMS_embedding_model_torchscript.pt"), map_location="cuda").eval()
    for mod in m.modules():
        if hasattr(mod, "_device"):
            setattr(mod, "_device", torch.device("cuda:0"))

    x = torch.zeros(256, 101, 2, device="cuda")
    x[:, 0, 0] = 350.0
    x[:, 0, 1] = 1.1
    x[:, 1:30, 0] = torch.linspace(50, 340, 29, device="cuda")
    x[:, 1:30, 1] = 0.5
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = m(x[:8])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(8):
            y = m(x)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    print(f"DreaMS bf16 batch=256 throughput: {2048/dt:.1f} spec/sec (out={tuple(y.shape)}, dtype={y.dtype})", flush=True)


if __name__ == "__main__":
    main()
