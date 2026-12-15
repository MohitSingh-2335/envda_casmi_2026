"""Competition evaluation metric (MRR@25) and submission validation."""

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from src.chemistry import canonicalize_smiles, smiles_to_inchikey14


def reciprocal_rank_at_k(
    predicted_smiles: Iterable[str],
    true_inchikey14: str,
    k: int = 25,
) -> float:
    """Compute RR@k for a single molecule using tautomer-canonicalized InChIKey14."""
    seen: set[str] = set()
    rank = 0
    for smi in predicted_smiles:
        ik14 = smiles_to_inchikey14(smi, tautomer_canon=True)
        if ik14 is None or ik14 in seen:
            continue
        seen.add(ik14)
        rank += 1
        if rank > k:
            break
        if ik14 == true_inchikey14:
            return 1.0 / rank
    return 0.0


def evaluate_mrr_at_k(
    predictions_by_mol: Mapping[str, list[str]],
    ground_truth_ik14_by_mol: Mapping[str, str],
    k: int = 25,
) -> dict[str, float]:
    """Evaluate MRR@k and top-k hit rates against ground-truth InChIKey14 values."""
    rrs: list[float] = []
    hits_1 = 0
    hits_5 = 0
    hits_k = 0

    for mol_id, true_ik14 in ground_truth_ik14_by_mol.items():
        preds = predictions_by_mol.get(mol_id, [])
        rr = reciprocal_rank_at_k(preds, true_ik14, k=k)
        rrs.append(rr)
        if rr == 1.0:
            hits_1 += 1
        if rr >= 0.2:
            hits_5 += 1
        if rr > 0.0:
            hits_k += 1

    n = max(len(rrs), 1)
    return {
        f"mrr@{k}": float(np.mean(rrs)) if rrs else 0.0,
        "top1_acc": hits_1 / n,
        "top5_acc": hits_5 / n,
        f"top{k}_acc": hits_k / n,
        "n_molecules": float(len(rrs)),
    }


def format_submission(
    sample_sub_df: pd.DataFrame,
    predictions_by_mol: Mapping[str, list[str]],
    k: int = 25,
    fallback_smiles: str = "CCO",
) -> pd.DataFrame:
    """Format ranked per-molecule SMILES predictions into exact competition CSV schema."""
    rows: list[str] = []
    for mol_id in sample_sub_df["molecule_id"]:
        raw_preds = predictions_by_mol.get(mol_id, [])
        seen_ik14: set[str] = set()
        clean_smiles: list[str] = []
        for smi in raw_preds:
            canon = canonicalize_smiles(smi)
            if canon is None:
                continue
            ik14 = smiles_to_inchikey14(canon, tautomer_canon=True)
            if ik14 is None or ik14 in seen_ik14:
                continue
            seen_ik14.add(ik14)
            clean_smiles.append(canon)
            if len(clean_smiles) >= k:
                break
        if not clean_smiles:
            clean_smiles = [fallback_smiles]
        rows.append(";".join(clean_smiles))

    out = sample_sub_df[["molecule_id"]].copy()
    out["smiles"] = rows
    return out


def validate_submission_df(
    sub_df: pd.DataFrame,
    sample_sub_df: pd.DataFrame,
    check_rdkit: bool = True,
) -> None:
    """Raise ValueError if a submission DataFrame violates any competition rule."""
    if list(sub_df.columns) != ["molecule_id", "smiles"]:
        raise ValueError(f"Invalid columns: {list(sub_df.columns)}")
    if len(sub_df) != len(sample_sub_df):
        raise ValueError(f"Row count mismatch: {len(sub_df)} != {len(sample_sub_df)}")
    if sub_df["molecule_id"].isna().any() or sub_df["smiles"].isna().any():
        raise ValueError("Submission contains null values.")
    if sub_df["molecule_id"].nunique() != len(sub_df):
        raise ValueError("Submission contains duplicate molecule_id values.")
    if set(sub_df["molecule_id"]) != set(sample_sub_df["molecule_id"]):
        raise ValueError("molecule_id set does not match sample_submission.")

    for row in sub_df.itertuples(index=False):
        parts = str(row.smiles).split(";")
        if not (1 <= len(parts) <= 25):
            raise ValueError(f"{row.molecule_id} has {len(parts)} guesses (must be 1..25).")
        if any(p.strip() == "" for p in parts):
            raise ValueError(f"{row.molecule_id} contains an empty SMILES candidate.")
        if check_rdkit:
            for p in parts:
                if canonicalize_smiles(p) is None:
                    raise ValueError(f"{row.molecule_id} contains invalid SMILES: {p}")
