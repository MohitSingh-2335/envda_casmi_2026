"""Unit tests for DreaMS formatting and DreaMSFPHead forward pass."""

import numpy as np
import torch

from src.dreams_head import DreaMSFPHead, spec_to_dreams_array


def test_spec_to_dreams_array_shape():
    mzs = np.array([50.0, 120.0, 450.0, 1100.0], dtype=np.float32)
    ints = np.array([0.2, 1.0, 0.4, 0.5], dtype=np.float32)
    arr = spec_to_dreams_array(mzs, ints, precursor_mz=460.0)
    assert arr.shape == (101, 2)
    assert arr[0, 0] == 460.0 and np.isclose(arr[0, 1], 1.1)
    assert np.all(arr[1:, 0] <= 1000.0)


def test_dreams_fp_head_forward():
    model = DreaMSFPHead(dreams_dim=1024, hidden_dim=128, proj_dim=64)
    bsz = 4
    emb = torch.randn(bsz, 1024)
    nm = torch.full((bsz,), 350.0)
    add = torch.zeros(bsz, dtype=torch.long)
    mode = torch.zeros(bsz, dtype=torch.long)
    ce = torch.full((bsz,), 3.5)
    tgt = (torch.rand(bsz, 2048 + 167) > 0.85).float()

    out = model(emb, nm, add, mode, ce, target_fp=tgt)
    assert out["fp_logits"].shape == (bsz, 2048 + 167)
    assert out["spec_emb"].shape == (bsz, 64)
    assert torch.isfinite(out["loss"])
