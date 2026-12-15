"""Download CC0 COCONUT natural-product CSV and MIT DreaMS TorchScript checkpoint."""

import sys
import zipfile
from pathlib import Path

import polars as pl
import requests
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EXT_DIR = ROOT / "data" / "external"
EXT_DIR.mkdir(parents=True, exist_ok=True)

COCONUT_URL = "https://coconut.s3.uni-jena.de/prod/downloads/2026-12/coconut_csv_lite-12-2026.zip"
COCONUT_ZIP = EXT_DIR / "coconut_csv_lite-12-2026.zip"


def download_file(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"Already downloaded: {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return
    print(f"Downloading {url} -> {dest}...", flush=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        got = 0
        tmp = dest.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    got += len(chunk)
        tmp.replace(dest)
    print(f"Finished {dest.name} ({got / 1e6:.1f} MB / {total / 1e6:.1f} MB)", flush=True)


def main() -> None:
    download_file(COCONUT_URL, COCONUT_ZIP)
    with zipfile.ZipFile(COCONUT_ZIP) as zf:
        names = zf.namelist()
        print("COCONUT zip entries:", names, flush=True)
        csv_name = [n for n in names if n.endswith(".csv")][0]
        csv_dest = EXT_DIR / Path(csv_name).name
        if not csv_dest.exists():
            with zf.open(csv_name) as src, open(csv_dest, "wb") as dst:
                while chunk := src.read(4 * 1024 * 1024):
                    dst.write(chunk)
    print(f"Extracted COCONUT CSV: {csv_dest.name} ({csv_dest.stat().st_size / 1e6:.1f} MB)", flush=True)
    coco_head = pl.read_csv(csv_dest, n_rows=5)
    print("COCONUT columns:", coco_head.columns, flush=True)
    print(coco_head.head(2), flush=True)

    # Check how many Val-Class23 structures exist in COCONUT
    val_c23 = pl.read_parquet(ROOT / "data" / "processed" / "val_class23_meta.parquet")
    val_iks = set(val_c23["inchikey14"].unique().to_list())
    if "standard_inchi_key" in coco_head.columns:
        coco_iks = (
            pl.scan_csv(csv_dest)
            .select(pl.col("standard_inchi_key").str.slice(0, 14).alias("ik14"))
            .unique()
            .collect()
        )
        coco_ik_set = set(coco_iks["ik14"].to_list())
        print(f"COCONUT unique InChIKey14: {len(coco_ik_set):,}; overlap with 500 Val-Class23: {len(val_iks & coco_ik_set)} / {len(val_iks)}", flush=True)

    # Download DreaMS TorchScript model directly via HTTPS (avoids hf-xet flakiness)
    dreams_dir = EXT_DIR / "dreams"
    dreams_dir.mkdir(parents=True, exist_ok=True)
    dreams_path = dreams_dir / "DreaMS_embedding_model_torchscript.pt"
    download_file(
        "https://huggingface.co/roman-bushuiev/DreaMS/resolve/main/DreaMS_embedding_model_torchscript.pt",
        dreams_path,
    )
    print("Downloaded DreaMS model:", dreams_path, flush=True)
    m = torch.jit.load(str(dreams_path), map_location="cpu")
    print("DreaMS TorchScript loaded OK. Forward signature:", m.forward.schema, flush=True)
    print(str(m.code)[:1200], flush=True)


if __name__ == "__main__":
    main()
