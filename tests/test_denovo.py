"""Unit tests for Stage 3 SMILES tokenizer and de novo Transformer."""

import torch

from src.denovo import DeNovoSpectrum2Smiles, SmilesRegexTokenizer


def test_smiles_regex_tokenizer_roundtrip():
    smiles = [
        "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
        "CC(=O)Oc1ccc(Cl)cc1[N+](=O)[O-]",
        "OCC1OC(O)C(O)C(O)C1O",
    ]
    tok = SmilesRegexTokenizer.fit(smiles, min_freq=1)
    for s in smiles:
        ids = tok.encode(s)
        assert ids[0] == tok.bos_id and ids[-1] == tok.eos_id
        assert tok.decode(ids) == s


def test_denovo_forward_and_generate():
    tok = SmilesRegexTokenizer()
    model = DeNovoSpectrum2Smiles(
        vocab_size=len(tok.itos),
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        d_model=64,
        n_heads=4,
        n_enc_layers=2,
        n_dec_layers=2,
        max_smiles_len=40,
    )
    bsz, n_peaks = 2, 12
    mzs = torch.rand(bsz, n_peaks) * 250.0 + 50.0
    ints = torch.rand(bsz, n_peaks)
    mask = torch.ones(bsz, n_peaks)
    prec = torch.full((bsz,), 300.0)
    nmass = torch.full((bsz,), 299.0)
    add = torch.zeros(bsz, dtype=torch.long)
    mode = torch.zeros(bsz, dtype=torch.long)
    ce = torch.full((bsz,), 3.5)

    e1 = tok.encode("CCO")
    e2 = tok.encode("c1ccccc1")
    mx = max(len(e1), len(e2))
    ids = torch.tensor([e1 + [tok.pad_id] * (mx - len(e1)), e2 + [tok.pad_id] * (mx - len(e2))], dtype=torch.long)
    loss = model(mzs, ints, mask, prec, nmass, add, mode, ce, ids)
    assert torch.isfinite(loss)

    gen_seq, gen_lp = model.generate(mzs, ints, mask, prec, nmass, add, mode, ce, n_samples=3, max_new_tokens=10)
    assert gen_seq.shape[0] == bsz and gen_seq.shape[1] == 3
    assert gen_lp.shape == (bsz, 3)
