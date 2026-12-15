"""Unit tests for chemistry standardization, adduct math, and MRR@25 scoring."""

import pandas as pd
import pytest

from src.chemistry import (
    ADDUCT_DELTAS,
    exact_neutral_mass,
    infer_neutral_mass,
    ppm_error,
    smiles_to_inchikey14,
)
from src.metrics import evaluate_mrr_at_k, format_submission, validate_submission_df


def test_glucose_tautomer_and_stereo_invariance():
    s1 = "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
    s2 = "OCC1OC(O)C(O)C(O)C1O"
    assert smiles_to_inchikey14(s1) == "WQZGKKKJIJFFOK"
    assert smiles_to_inchikey14(s2) == "WQZGKKKJIJFFOK"


def test_adduct_mass_roundtrip():
    caffeine = "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"
    m = exact_neutral_mass(caffeine)
    assert m is not None
    for adduct, delta in ADDUCT_DELTAS.items():
        mz = m + delta
        recovered = infer_neutral_mass(mz, adduct)
        assert recovered is not None
        assert abs(ppm_error(recovered, m)) < 1e-6


def test_mrr_at_25_deduplicates_tautomers():
    truth = {"m1": "WQZGKKKJIJFFOK", "m2": "RYYVLZVUVIJVGH"}
    preds = {
        "m1": [
            "CCO",
            "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
        ],
        "m2": [
            "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
            "OCC1OC(O)C(O)C(O)C1O",  # duplicate skeleton, must not advance rank!
            "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
        ],
    }
    res = evaluate_mrr_at_k(preds, truth, k=25)
    assert pytest.approx(res["mrr@25"], rel=1e-6) == (0.5 + 0.5) / 2


def test_submission_formatter_and_validator():
    sample = pd.DataFrame({"molecule_id": ["m1", "m2"], "smiles": ["CCO", "CCO"]})
    preds = {
        "m1": ["invalid_smiles", "OCC", "CCO", "c1ccccc1"],
        "m2": [],
    }
    sub = format_submission(sample, preds, k=25)
    validate_submission_df(sub, sample, check_rdkit=True)
    # OCC and CCO share the same InChIKey14, so only 2 unique entries remain for m1
    assert len(sub.loc[0, "smiles"].split(";")) == 2
    assert sub.loc[1, "smiles"] == "CCO"
