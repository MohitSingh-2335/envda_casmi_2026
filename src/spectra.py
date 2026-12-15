"""Tandem mass spectrum cleaning, vectorization, and exact similarity scoring."""

from typing import Tuple

import numpy as np


def clean_spectrum(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    min_rel_intensity: float = 0.005,
    max_peaks: int = 128,
    precursor_window_da: float = 2.0,
    remove_precursor_peak: bool = False,
    sqrt_transform: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean, filter, truncate, and L2-normalize an MS/MS peak list."""
    mzs_arr = np.asarray(mzs, dtype=np.float32)
    ints_arr = np.asarray(intensities, dtype=np.float32)

    if len(mzs_arr) == 0 or len(ints_arr) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    max_int = float(np.max(ints_arr))
    if max_int <= 0.0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
    ints_arr = ints_arr / max_int

    mask = (mzs_arr > 0.0) & (ints_arr >= min_rel_intensity) & (mzs_arr <= precursor_mz + precursor_window_da)
    if remove_precursor_peak:
        mask &= np.abs(mzs_arr - precursor_mz) > 1.5

    mzs_arr = mzs_arr[mask]
    ints_arr = ints_arr[mask]

    if len(mzs_arr) == 0:
        return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)

    if len(mzs_arr) > max_peaks:
        top_idx = np.argpartition(ints_arr, -max_peaks)[-max_peaks:]
        mzs_arr = mzs_arr[top_idx]
        ints_arr = ints_arr[top_idx]

    order = np.argsort(mzs_arr)
    mzs_arr = mzs_arr[order]
    ints_arr = ints_arr[order]

    if sqrt_transform:
        ints_arr = np.sqrt(ints_arr)

    norm = float(np.linalg.norm(ints_arr))
    if norm > 0.0:
        ints_arr = ints_arr / norm
    return mzs_arr, ints_arr


def greedy_cosine_similarity(
    mz1: np.ndarray,
    int1: np.ndarray,
    mz2: np.ndarray,
    int2: np.ndarray,
    tol_da: float = 0.02,
    shift_da: float = 0.0,
) -> float:
    """Compute exact greedy 1-to-1 matched cosine similarity (optionally shifted by precursor delta)."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0

    # Two-pointer merge when shift_da == 0, or two-pass candidate pairing when shift_da != 0
    if abs(shift_da) < 1e-9:
        diff = np.abs(mz1[:, None] - mz2[None, :])
        matches = np.argwhere(diff <= tol_da)
    else:
        diff0 = np.abs(mz1[:, None] - mz2[None, :])
        diff_s = np.abs((mz1[:, None] - mz2[None, :]) - shift_da)
        matches = np.argwhere((diff0 <= tol_da) | (diff_s <= tol_da))

    if len(matches) == 0:
        return 0.0

    # Sort candidate pairs by descending product int1[i] * int2[j] for deterministic 1-to-1 matching
    products = int1[matches[:, 0]] * int2[matches[:, 1]]
    order = np.argsort(products)[::-1]

    used1 = np.zeros(len(mz1), dtype=bool)
    used2 = np.zeros(len(mz2), dtype=bool)
    score = 0.0
    for idx in order:
        i, j = int(matches[idx, 0]), int(matches[idx, 1])
        if not used1[i] and not used2[j]:
            used1[i] = True
            used2[j] = True
            score += float(products[idx])
    return float(min(score, 1.0))


def spectral_entropy_similarity(
    mz1: np.ndarray,
    int1: np.ndarray,
    mz2: np.ndarray,
    int2: np.ndarray,
    tol_da: float = 0.02,
) -> float:
    """Compute unweighted MS/MS spectral entropy similarity in [0, 1] (Li et al., Nature Methods)."""
    if len(mz1) == 0 or len(mz2) == 0:
        return 0.0

    # Convert L2-normalized intensities back to L1 probability distributions
    p1 = int1 * int1 if np.isclose(np.linalg.norm(int1), 1.0, atol=1e-2) else int1
    p2 = int2 * int2 if np.isclose(np.linalg.norm(int2), 1.0, atol=1e-2) else int2
    s1 = float(np.sum(p1))
    s2 = float(np.sum(p2))
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    p1 = p1 / s1
    p2 = p2 / s2

    # Merge peaks within tol_da greedily
    diff = np.abs(mz1[:, None] - mz2[None, :])
    matches = np.argwhere(diff <= tol_da)
    used1 = np.zeros(len(mz1), dtype=bool)
    used2 = np.zeros(len(mz2), dtype=bool)
    merged: list[float] = []

    if len(matches) > 0:
        products = p1[matches[:, 0]] * p2[matches[:, 1]]
        for idx in np.argsort(products)[::-1]:
            i, j = int(matches[idx, 0]), int(matches[idx, 1])
            if not used1[i] and not used2[j]:
                used1[i] = True
                used2[j] = True
                merged.append(0.5 * float(p1[i] + p2[j]))

    for i in range(len(p1)):
        if not used1[i]:
            merged.append(0.5 * float(p1[i]))
    for j in range(len(p2)):
        if not used2[j]:
            merged.append(0.5 * float(p2[j]))

    pmix = np.asarray(merged, dtype=np.float64)
    pmix = pmix[pmix > 0.0]

    def _entropy(p: np.ndarray) -> float:
        p = p[p > 0.0]
        return float(-np.sum(p * np.log(p)))

    h_mix = _entropy(pmix)
    h_1 = _entropy(p1)
    h_2 = _entropy(p2)
    sim = 1.0 - (2.0 * h_mix - h_1 - h_2) / np.log(4.0)
    return float(np.clip(sim, 0.0, 1.0))


def bin_spectrum(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    max_mz: float = 1200.0,
    bin_size: float = 0.2,
    include_neutral_loss: bool = True,
) -> np.ndarray:
    """Convert cleaned spectrum into a fixed-length L2-normalized dense/sparse feature vector."""
    n_bins = int(np.ceil(max_mz / bin_size))
    vec = np.zeros(n_bins * (2 if include_neutral_loss else 1), dtype=np.float32)
    if len(mzs) == 0:
        return vec

    idx = np.clip((mzs / bin_size).astype(np.int32), 0, n_bins - 1)
    np.maximum.at(vec[:n_bins], idx, intensities)

    if include_neutral_loss:
        nl = precursor_mz - mzs
        nl_mask = (nl >= 0.0) & (nl < max_mz)
        if np.any(nl_mask):
            nl_idx = np.clip((nl[nl_mask] / bin_size).astype(np.int32), 0, n_bins - 1)
            np.maximum.at(vec[n_bins:], nl_idx, intensities[nl_mask])

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec
