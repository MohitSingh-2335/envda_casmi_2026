"""Unit tests for Stage 2 fingerprint model and multi-stage ensemble fusion."""

import numpy as np
import torch

from src.ensemble import blend_ranked_candidates
from src.fp_model import (
    SpectrumFPNet,
    compute_mol_fp_and_maccs,
    score_candidates_from_fp,
    unpack_fp_batch,
)


def test_fp_packing_roundtrip():
    res = compute_mol_fp_and_maccs("CN1C=NC2=C1C(=O)N(C)C(=O)N2C")
    assert res is not None
    p_morg, p_macc = res
    assert p_morg.shape == (256,)
    assert p_macc.shape == (21,)
    morg, macc = unpack_fp_batch(p_morg[None, :], p_macc[None, :])
    assert morg.shape == (1, 2048)
    assert macc.shape == (1, 167)
    assert morg.sum() > 5
    assert macc.sum() > 5


def test_spectrum_fp_net_forward():
    model = SpectrumFPNet(d_model=64, n_heads=4, n_layers=2, proj_dim=32)
    bsz, n_peaks = 4, 16
    mzs = torch.rand(bsz, n_peaks) * 300.0 + 50.0
    ints = torch.rand(bsz, n_peaks)
    mask = torch.ones(bsz, n_peaks)
    prec = torch.full((bsz,), 350.0)
    nmass = torch.full((bsz,), 349.0)
    add = torch.zeros(bsz, dtype=torch.long)
    mode = torch.zeros(bsz, dtype=torch.long)
    ce = torch.full((bsz,), 3.5)
    target = (torch.rand(bsz, 2048 + 167) > 0.85).float()

    out = model(mzs, ints, mask, prec, nmass, add, mode, ce, target_fp=target)
    assert out["fp_logits"].shape == (bsz, 2048 + 167)
    assert out["spec_emb"].shape == (bsz, 32)
    assert torch.isfinite(out["loss"])


def test_score_candidates_ranks_exact_match_first():
    rng = np.random.default_rng(0)
    cand_fp = (rng.random((10, 2215)) > 0.85).astype(np.float32)
    pred_probs = cand_fp[3] * 0.9 + 0.05
    scores = score_candidates_from_fp(pred_probs, cand_fp)
    assert int(np.argmax(scores)) == 3


def test_ensemble_blending_deduplicates():
    s1 = {"m1": [("IK_A", "CCO", 0.90), ("IK_B", "c1ccccc1", 0.70)]}
    s2 = {"m1": [("IK_A", "OCC", 0.85), ("IK_C", "CC(=O)O", 0.80)]}
    out = blend_ranked_candidates(s1, s2, max_candidates=25)
    assert len(out["m1"]) == 3
    assert out["m1"][0] == "CCO"


def test_ensemble_blending_s1_bonus_and_s3_synergy():
    s1 = {"m1": [("IK_B", "c1ccccc1", 0.50)]}
    s2 = {"m1": [("IK_A", "CCO", 0.90), ("IK_B", "c1ccccc1", 0.88)]}
    s3 = {"m1": [("IK_B", "c1ccccc1", 0.85), ("IK_D", "CCN", 1.20)]}
    out = blend_ranked_candidates(
        s1, s2, s3, s1_high_thresh=0.82, s1_mid_thresh=0.65, s1_bonus=0.20, s3_offset=-0.05, s3_reserve=2
    )
    # IK_D (high S3 score) and IK_B (S1+S2+S3 synergy) both appear in valid canonical output
    assert len(out["m1"]) == 3
    assert set(out["m1"]) == {"CCO", "c1ccccc1", "CCN"}
