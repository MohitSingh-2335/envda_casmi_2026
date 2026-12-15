"""Unit tests for MS/MS spectrum cleaning and similarity metrics."""

import numpy as np
import pytest

from src.spectra import (
    bin_spectrum,
    clean_spectrum,
    greedy_cosine_similarity,
    spectral_entropy_similarity,
)


def test_clean_spectrum_filters_and_normalizes():
    mzs = np.array([50.0, 100.0, 200.0, 500.0])
    ints = np.array([0.001, 0.5, 1.0, 0.9])
    cmz, cint = clean_spectrum(mzs, ints, precursor_mz=200.0, min_rel_intensity=0.01)
    assert np.all(cmz <= 202.0)
    assert 50.0 not in cmz
    assert pytest.approx(np.linalg.norm(cint), rel=1e-5) == 1.0


def test_exact_and_modified_cosine_similarity():
    mz1 = np.array([100.0, 150.0, 200.0], dtype=np.float32)
    in1 = np.array([0.4, 0.8, 0.4472136], dtype=np.float32)
    in1 /= np.linalg.norm(in1)
    assert pytest.approx(greedy_cosine_similarity(mz1, in1, mz1, in1), rel=1e-5) == 1.0

    # Shifted spectrum (+17 Da NH4 vs H adduct)
    mz2 = np.array([100.0, 167.0, 217.0], dtype=np.float32)
    mod_sim = greedy_cosine_similarity(mz1, in1, mz2, in1, tol_da=0.02, shift_da=-17.0)
    assert pytest.approx(mod_sim, rel=1e-5) == 1.0


def test_spectral_entropy_identical_is_one():
    mz = np.array([80.0, 120.0, 180.0], dtype=np.float32)
    ints = np.array([0.5, 0.8, 0.2], dtype=np.float32)
    ints /= np.linalg.norm(ints)
    assert pytest.approx(spectral_entropy_similarity(mz, ints, mz, ints), rel=1e-5) == 1.0


def test_bin_spectrum_shape_and_norm():
    mz = np.array([100.1, 150.3], dtype=np.float32)
    ints = np.array([0.6, 0.8], dtype=np.float32)
    vec = bin_spectrum(mz, ints, precursor_mz=200.0, max_mz=1000.0, bin_size=1.0)
    assert vec.shape == (2000,)
    assert pytest.approx(np.linalg.norm(vec), rel=1e-5) == 1.0
