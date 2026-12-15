"""Unit tests for Stage 1 spectral retrieval index loading and multi-spectrum pooling."""

import numpy as np
import pandas as pd

from src.chemistry import ADDUCT_DELTAS, exact_neutral_mass
from src.retrieval import load_mass_filtered_reference_index, retrieve_class1_candidates


def test_stage1_end_to_end_retrieval_on_synthetic_parquet(tmp_path):
    caffeine = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
    aspirin = "CC(=O)Oc1ccccc1C(=O)O"
    m_caf = exact_neutral_mass(caffeine)
    m_asp = exact_neutral_mass(aspirin)
    assert m_caf is not None and m_asp is not None

    train_df = pd.DataFrame({
        "ingest_lib": ["gnps", "riken"],
        "normalized_smiles": [caffeine, aspirin],
        "adduct": ["[M+H]+", "[M+H]+"],
        "ionization_mode": ["positive", "positive"],
        "precursor_mz": [m_caf + ADDUCT_DELTAS["[M+H]+"], m_asp + ADDUCT_DELTAS["[M+H]+"]],
        "precursor_error_ppm": [1.0, 1.5],
        "ms2_mzs": [np.array([110.05, 138.06, 150.07], dtype=np.float32), np.array([121.03, 138.03, 163.04], dtype=np.float32)],
        "ms2_normalized_intensities": [np.array([0.4, 1.0, 0.5], dtype=np.float32), np.array([0.8, 1.0, 0.3], dtype=np.float32)],
        "num_peaks": [3, 3],
    })
    train_p = tmp_path / "train.parquet"
    train_df.to_parquet(train_p)

    # Query caffeine as [M+NH4]+ (cross-adduct shifted precursor m/z!)
    q_prec = m_caf + ADDUCT_DELTAS["[M+NH4]+"]
    q_df = pd.DataFrame({
        "molecule_id": ["mol_caf"],
        "adduct": ["[M+NH4]+"],
        "ionization_mode": ["positive"],
        "precursor_mz": [q_prec],
        "ms2_mzs": [np.array([110.05, 138.06, 150.07], dtype=np.float32)],
        "ms2_normalized_intensities": [np.array([0.4, 1.0, 0.5], dtype=np.float32)],
    })

    idx = load_mass_filtered_reference_index(train_p, [m_caf], tol_ppm=25.0)
    res = retrieve_class1_candidates(q_df, idx, tol_ppm=25.0)
    assert "mol_caf" in res
    assert len(res["mol_caf"]) == 1
    assert res["mol_caf"][0][1] == caffeine
    assert res["mol_caf"][0][2] > 0.5
