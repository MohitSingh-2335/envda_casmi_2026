"""Stage 1 (Class 1): Fast precursor-mass-indexed MS/MS spectral library retrieval."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from scipy import sparse

from src.chemistry import exact_neutral_mass, infer_neutral_mass, ppm_error, smiles_to_inchikey14
from src.spectra import (
    clean_spectrum,
    greedy_cosine_similarity,
    spectral_entropy_similarity,
)

# Dual-offset 0.1 Da binning (shifted by 0.05 Da) avoids bin-boundary misses completely
BIN_SIZE = 0.1
MAX_MZ = 1200.0
N_HALF_BINS = int(np.ceil(MAX_MZ / BIN_SIZE))


def _to_pandas(df: Any) -> pd.DataFrame:
    if isinstance(df, pd.DataFrame):
        return df
    if hasattr(df, "to_pandas"):
        return df.to_pandas()
    raise TypeError(f"Unsupported DataFrame type: {type(df)}")


def build_dual_sparse_matrix(
    mzs_list: list[np.ndarray],
    ints_list: list[np.ndarray],
    precursor_mzs: np.ndarray,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """Build L2-normalized sparse CSR matrices for fragments and neutral losses."""
    frag_rows, frag_cols, frag_vals = [], [], []
    nl_rows, nl_cols, nl_vals = [], [], []
    n_cols = 2 * N_HALF_BINS

    for r_idx, (mzs, ints, pmz) in enumerate(zip(mzs_list, ints_list, precursor_mzs)):
        if len(mzs) == 0:
            continue
        valid_f = (mzs >= 0.0) & (mzs < MAX_MZ - BIN_SIZE)
        if np.any(valid_f):
            fmz = mzs[valid_f]
            fin = ints[valid_f]
            b1 = np.clip((fmz / BIN_SIZE).astype(np.int32), 0, N_HALF_BINS - 1)
            b2 = np.clip(((fmz + 0.5 * BIN_SIZE) / BIN_SIZE).astype(np.int32), 0, N_HALF_BINS - 1) + N_HALF_BINS
            cols = np.concatenate([b1, b2])
            vals = np.concatenate([fin, fin]) * 0.70710677
            frag_rows.append(np.full(len(cols), r_idx, dtype=np.int32))
            frag_cols.append(cols)
            frag_vals.append(vals)

        nl = float(pmz) - mzs
        valid_nl = (nl >= 0.0) & (nl < MAX_MZ - BIN_SIZE)
        if np.any(valid_nl):
            nlm = nl[valid_nl]
            nli = ints[valid_nl]
            norm_nl = float(np.linalg.norm(nli))
            if norm_nl > 0.0:
                nli = nli / norm_nl
            b1 = np.clip((nlm / BIN_SIZE).astype(np.int32), 0, N_HALF_BINS - 1)
            b2 = np.clip(((nlm + 0.5 * BIN_SIZE) / BIN_SIZE).astype(np.int32), 0, N_HALF_BINS - 1) + N_HALF_BINS
            cols = np.concatenate([b1, b2])
            vals = np.concatenate([nli, nli]) * 0.70710677
            nl_rows.append(np.full(len(cols), r_idx, dtype=np.int32))
            nl_cols.append(cols)
            nl_vals.append(vals)

    n_rows = len(mzs_list)
    if frag_rows:
        f_mat = sparse.csr_matrix(
            (np.concatenate(frag_vals), (np.concatenate(frag_rows), np.concatenate(frag_cols))),
            shape=(n_rows, n_cols),
            dtype=np.float32,
        )
    else:
        f_mat = sparse.csr_matrix((n_rows, n_cols), dtype=np.float32)

    if nl_rows:
        nl_mat = sparse.csr_matrix(
            (np.concatenate(nl_vals), (np.concatenate(nl_rows), np.concatenate(nl_cols))),
            shape=(n_rows, n_cols),
            dtype=np.float32,
        )
    else:
        nl_mat = sparse.csr_matrix((n_rows, n_cols), dtype=np.float32)

    return f_mat, nl_mat


@dataclass
class SpectralIndex:
    """In-memory mass-sorted spectral reference library."""

    masses: np.ndarray  # float64 sorted ascending (theoretical neutral mass)
    precursor_mzs: np.ndarray  # float32
    adducts: list[str]
    modes: list[str]
    taut_ik14: list[str]
    smiles: list[str]
    ingest_libs: list[str]
    mzs_list: list[np.ndarray]
    ints_list: list[np.ndarray]
    frag_csr: sparse.csr_matrix
    nl_csr: sparse.csr_matrix


def load_mass_filtered_reference_index(
    train_parquet_path: str | Path,
    query_masses: Iterable[float],
    struct_table_path: Optional[str | Path] = None,
    tol_ppm: float = 30.0,
    max_lib_ppm_err: float = 40.0,
    exclude_taut_ik14: Optional[set[str]] = None,
    exclude_row_indices: Optional[set[int]] = None,
    min_peaks: int = 3,
) -> SpectralIndex:
    """Load ONLY train.parquet spectra whose theoretical mass falls near any query mass."""
    q_arr = np.sort(np.asarray([m for m in query_masses if m is not None and m > 0], dtype=np.float64))
    if len(q_arr) == 0:
        raise ValueError("No valid query neutral masses provided.")

    intervals: list[tuple[float, float]] = []
    rel = tol_ppm * 1e-6
    for m in q_arr:
        lo, hi = m * (1.0 - rel), m * (1.0 + rel)
        if intervals and lo <= intervals[-1][1]:
            intervals[-1] = (intervals[-1][0], max(intervals[-1][1], hi))
        else:
            intervals.append((lo, hi))

    cols = [
        "ingest_lib",
        "normalized_smiles",
        "adduct",
        "ionization_mode",
        "precursor_mz",
        "precursor_error_ppm",
        "ms2_mzs",
        "ms2_normalized_intensities",
        "num_peaks",
    ]

    # Fast structure-first filtering using pure pandas/pyarrow
    cand_smiles_set: Optional[set[str]] = None
    struct_map: dict[str, tuple[str, float]] = {}
    if struct_table_path is not None:
        structs = pd.read_parquet(struct_table_path, columns=["normalized_smiles", "taut_ik14", "exact_mass"])
        lo_arr = np.array([iv[0] for iv in intervals], dtype=np.float64)
        hi_arr = np.array([iv[1] for iv in intervals], dtype=np.float64)
        s_mass = structs["exact_mass"].to_numpy(dtype=np.float64)
        idx_hi = np.searchsorted(lo_arr, s_mass, side="right") - 1
        in_window = (idx_hi >= 0) & (s_mass <= hi_arr[np.maximum(idx_hi, 0)])
        matched = structs.loc[in_window]
        if exclude_taut_ik14:
            matched = matched[~matched["taut_ik14"].isin(exclude_taut_ik14)]
        cand_smiles_set = set(matched["normalized_smiles"].tolist())
        struct_map = dict(zip(matched["normalized_smiles"], zip(matched["taut_ik14"], matched["exact_mass"])))

    # Read metadata first if excluding row_idx, otherwise filter via pyarrow predicate pushdown
    if exclude_row_indices:
        meta_df = pd.read_parquet(train_parquet_path, columns=["normalized_smiles", "num_peaks", "precursor_error_ppm"])
        meta_df["row_idx"] = np.arange(len(meta_df), dtype=np.int64)
        mask = (meta_df["num_peaks"] >= min_peaks) & (
            meta_df["precursor_error_ppm"].isna() | (meta_df["precursor_error_ppm"].abs() <= max_lib_ppm_err)
        )
        if cand_smiles_set is not None:
            mask &= meta_df["normalized_smiles"].isin(cand_smiles_set)
        mask &= ~meta_df["row_idx"].isin(exclude_row_indices)
        keep_indices = set(meta_df.loc[mask, "row_idx"].tolist())
        df = pd.read_parquet(train_parquet_path, columns=cols)
        df = df.iloc[sorted(keep_indices)].reset_index(drop=True)
    else:
        filters = [("num_peaks", ">=", min_peaks)]
        if cand_smiles_set is not None:
            if not cand_smiles_set:
                df = pd.DataFrame(columns=cols)
            else:
                filters.append(("normalized_smiles", "in", list(cand_smiles_set)))
                df = pd.read_parquet(train_parquet_path, columns=cols, filters=filters)
        else:
            df = pd.read_parquet(train_parquet_path, columns=cols, filters=filters)
        if len(df) > 0:
            ppm_ok = df["precursor_error_ppm"].isna() | (df["precursor_error_ppm"].abs() <= max_lib_ppm_err)
            df = df.loc[ppm_ok].reset_index(drop=True)

    masses_list, ik_list, keep_mask = [], [], []
    for smi in df["normalized_smiles"].tolist():
        if smi in struct_map:
            ik14, em = struct_map[smi]
        else:
            ik14 = smiles_to_inchikey14(smi, tautomer_canon=True) or ""
            em = exact_neutral_mass(smi) or 0.0
        keep = bool(ik14 and em > 0.0 and (not exclude_taut_ik14 or ik14 not in exclude_taut_ik14))
        keep_mask.append(keep)
        masses_list.append(em)
        ik_list.append(ik14)

    df["_exact_mass"] = masses_list
    df["_taut_ik14"] = ik_list
    df = df.loc[keep_mask].sort_values("_exact_mass").reset_index(drop=True)

    raw_mzs = df["ms2_mzs"].tolist()
    raw_ints = df["ms2_normalized_intensities"].tolist()
    precs = df["precursor_mz"].to_numpy(dtype=np.float32)

    cleaned_mzs: list[np.ndarray] = []
    cleaned_ints: list[np.ndarray] = []
    for m_arr, i_arr, pmz in zip(raw_mzs, raw_ints, precs):
        cm, ci = clean_spectrum(
            m_arr, i_arr, precursor_mz=float(pmz), min_rel_intensity=0.005, max_peaks=96, remove_precursor_peak=True
        )
        cleaned_mzs.append(cm)
        cleaned_ints.append(ci)

    frag_csr, nl_csr = build_dual_sparse_matrix(cleaned_mzs, cleaned_ints, precs)

    return SpectralIndex(
        masses=df["_exact_mass"].to_numpy(dtype=np.float64),
        precursor_mzs=precs,
        adducts=df["adduct"].tolist(),
        modes=df["ionization_mode"].tolist(),
        taut_ik14=df["_taut_ik14"].tolist(),
        smiles=df["normalized_smiles"].tolist(),
        ingest_libs=df["ingest_lib"].tolist(),
        mzs_list=cleaned_mzs,
        ints_list=cleaned_ints,
        frag_csr=frag_csr,
        nl_csr=nl_csr,
    )


def retrieve_class1_candidates(
    queries_df: Any,
    index: SpectralIndex,
    tol_ppm: float = 25.0,
    top_coarse_direct: int = 80,
    top_coarse_nl: int = 40,
    exact_tol_da: float = 0.02,
    min_score: float = 0.0,
) -> dict[str, list[tuple[str, str, float]]]:
    """Retrieve and rank Class 1 spectral matches per molecule_id."""
    q_df = _to_pandas(queries_df)
    q_precs = q_df["precursor_mz"].to_numpy(dtype=np.float32)
    q_adducts = q_df["adduct"].tolist()
    q_modes = q_df["ionization_mode"].tolist()
    q_mol_ids = q_df["molecule_id"].tolist()

    q_mzs_list, q_ints_list, q_masses = [], [], []
    for m_arr, i_arr, pmz, add in zip(
        q_df["ms2_mzs"].tolist(),
        q_df["ms2_normalized_intensities"].tolist(),
        q_precs,
        q_adducts,
    ):
        cm, ci = clean_spectrum(
            m_arr, i_arr, precursor_mz=float(pmz), min_rel_intensity=0.005, max_peaks=96, remove_precursor_peak=True
        )
        q_mzs_list.append(cm)
        q_ints_list.append(ci)
        q_masses.append(infer_neutral_mass(float(pmz), add))

    q_frag_csr, q_nl_csr = build_dual_sparse_matrix(q_mzs_list, q_ints_list, q_precs)

    mol_spec_scores: dict[str, list[tuple[float, dict[str, tuple[float, str]]]]] = defaultdict(list)
    rel = tol_ppm * 1e-6

    for q_idx in range(len(q_df)):
        qm = q_masses[q_idx]
        if qm is None or qm <= 0.0:
            continue
        q_mz = q_mzs_list[q_idx]
        q_in = q_ints_list[q_idx]
        spec_weight = float(min(len(q_mz), 20)) / 20.0
        if spec_weight <= 0.0:
            continue

        lo = int(np.searchsorted(index.masses, qm * (1.0 - rel), side="left"))
        hi = int(np.searchsorted(index.masses, qm * (1.0 + rel), side="right"))
        if hi <= lo:
            mol_spec_scores[q_mol_ids[q_idx]].append((spec_weight, {}))
            continue

        f_scores = np.asarray((q_frag_csr[q_idx] @ index.frag_csr[lo:hi].T).todense()).ravel()
        nl_scores = np.asarray((q_nl_csr[q_idx] @ index.nl_csr[lo:hi].T).todense()).ravel()

        n_cand = hi - lo
        if n_cand > top_coarse_direct + top_coarse_nl:
            top_f = np.argpartition(f_scores, -min(top_coarse_direct, n_cand))[-min(top_coarse_direct, n_cand):]
            top_n = np.argpartition(nl_scores, -min(top_coarse_nl, n_cand))[-min(top_coarse_nl, n_cand):]
            local_indices = np.unique(np.concatenate([top_f, top_n]))
        else:
            local_indices = np.arange(n_cand)

        spec_hits: dict[str, tuple[float, str]] = {}
        q_prec = float(q_precs[q_idx])
        q_add = q_adducts[q_idx]
        q_mode = q_modes[q_idx]

        for loc_i in local_indices:
            lib_i = lo + int(loc_i)
            r_mz = index.mzs_list[lib_i]
            r_in = index.ints_list[lib_i]
            r_prec = float(index.precursor_mzs[lib_i])

            cos = greedy_cosine_similarity(q_mz, q_in, r_mz, r_in, tol_da=exact_tol_da, shift_da=0.0)
            if q_add == index.adducts[lib_i] and abs(q_prec - r_prec) < 0.15:
                mod_cos = cos
            else:
                mod_cos = greedy_cosine_similarity(
                    q_mz, q_in, r_mz, r_in, tol_da=exact_tol_da, shift_da=(q_prec - r_prec)
                )
            ent = spectral_entropy_similarity(q_mz, q_in, r_mz, r_in, tol_da=exact_tol_da)

            err_ppm = abs(ppm_error(qm, float(index.masses[lib_i])))
            mass_prior = float(np.exp(-0.5 * (err_ppm / 6.0) ** 2))
            same_mode = 1.0 if q_mode == index.modes[lib_i] else 0.70
            same_adduct = 1.00 if q_add == index.adducts[lib_i] else 0.92

            if len(q_mz) > 0 and len(r_mz) > 0:
                min_d = np.min(np.abs(q_mz[:, None] - r_mz[None, :]), axis=1)
                n_matched = int(np.sum(min_d <= exact_tol_da))
            else:
                n_matched = 0
            match_conf = 1.0 - float(np.exp(-n_matched / 2.5))

            sim = (0.45 * cos + 0.30 * ent + 0.25 * mod_cos) * same_mode * same_adduct * (0.85 + 0.15 * mass_prior) * (0.35 + 0.65 * match_conf)
            if sim < min_score:
                continue

            ik14 = index.taut_ik14[lib_i]
            prev = spec_hits.get(ik14)
            if prev is None or sim > prev[0]:
                spec_hits[ik14] = (sim, index.smiles[lib_i])

        mol_spec_scores[q_mol_ids[q_idx]].append((spec_weight, spec_hits))

    results: dict[str, list[tuple[str, str, float]]] = {}
    for mol_id, spec_list in mol_spec_scores.items():
        if not spec_list:
            results[mol_id] = []
            continue
        total_w = sum(w for w, _ in spec_list)
        cand_scores: dict[str, list[float]] = defaultdict(list)
        cand_weights: dict[str, float] = defaultdict(float)
        cand_best_smi: dict[str, tuple[float, str]] = {}

        for w, hits in spec_list:
            for ik14, (sc, smi) in hits.items():
                cand_scores[ik14].append(sc)
                cand_weights[ik14] += w * sc
                if ik14 not in cand_best_smi or sc > cand_best_smi[ik14][0]:
                    cand_best_smi[ik14] = (sc, smi)

        ranked: list[tuple[str, str, float]] = []
        for ik14, scs in cand_scores.items():
            w_mean = cand_weights[ik14] / max(total_w, 1e-6)
            mx = max(scs)
            agg_score = 0.65 * w_mean + 0.35 * mx
            ranked.append((ik14, cand_best_smi[ik14][1], float(agg_score)))

        ranked.sort(key=lambda x: x[2], reverse=True)
        results[mol_id] = ranked
    return results
