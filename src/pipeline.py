"""Unified 3-stage offline inference pipeline (Class 1 spectral, Class 2 FP+DreaMS retrieval, Class 3 de novo)."""

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import torch

from src.chemistry import canonicalize_smiles, exact_neutral_mass, infer_neutral_mass, smiles_to_inchikey14
from src.denovo import DeNovoSpectrum2Smiles, SmilesRegexTokenizer
from src.dreams_head import DreaMSFPHead, load_dreams_torchscript, spec_to_dreams_array
from src.ensemble import blend_ranked_candidates
from src.fp_model import (
    SpectrumFPNet,
    compute_mol_fp_and_maccs,
    encode_adduct_id,
    extract_collision_energy_scalar,
    score_candidates_from_fp,
    unpack_fp_batch,
)
from src.metrics import format_submission, validate_submission_df
from src.retrieval import _to_pandas, load_mass_filtered_reference_index, retrieve_class1_candidates
from src.spectra import clean_spectrum


def _prepare_spec_tensors(df: pd.DataFrame):
    cleaned = []
    raw_mzs = df["ms2_mzs"].tolist()
    raw_ints = df["ms2_normalized_intensities"].tolist()
    precs = df["precursor_mz"].tolist()
    adds = df["adduct"].tolist()
    modes = df["ionization_mode"].tolist()
    ces = df["collision_energy_ev"].tolist()
    for mz, inten, pmz, add, mode, ce in zip(raw_mzs, raw_ints, precs, adds, modes, ces):
        cm, ci = clean_spectrum(mz, inten, precursor_mz=float(pmz), min_rel_intensity=0.005, max_peaks=64)
        nm = infer_neutral_mass(float(pmz), add) or float(pmz)
        cleaned.append((
            cm,
            ci,
            float(pmz),
            float(nm),
            encode_adduct_id(add),
            0 if mode == "positive" else 1,
            float(np.log1p(extract_collision_energy_scalar(ce))),
        ))
    return cleaned


@torch.inference_mode()
def run_stage2_predictions(
    query_df: Any,
    fp_ckpt_path: Path,
    cand_meta_path: Path,
    cand_fps_path: Path,
    device: torch.device,
    tol_ppm: float = 25.0,
    exclude_val_c23_train_only: bool = False,
    coconut_bonus: float = 0.015,
    top_k_out: int = 40,
    dreams_backbone_path: Optional[Path] = None,
    dreams_head_ckpt_path: Optional[Path] = None,
    w_fp: float = 0.80,
) -> tuple[dict[str, list[tuple[str, str, float]]], dict[str, tuple[np.ndarray, np.ndarray, float]]]:
    """Run Stage 2 SpectrumFPNet (+ optional DreaMSFPHead) candidate retrieval."""
    q_df = _to_pandas(query_df)
    ckpt = torch.load(str(fp_ckpt_path), map_location="cpu", weights_only=False)
    model = SpectrumFPNet(**ckpt["config"]).to(device).eval()
    model.load_state_dict(ckpt["model_state"])

    cleaned = _prepare_spec_tensors(q_df)
    mol_ids = q_df["molecule_id"].tolist()
    all_probs, all_embs = [], []

    bsz = 128
    for start in range(0, len(cleaned), bsz):
        chunk = cleaned[start : start + bsz]
        n = len(chunk)
        max_p = max((len(x[0]) for x in chunk), default=1)
        max_p = max(max_p, 1)
        mzs_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        ints_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        mask_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        for i, (cm, ci, *_rest) in enumerate(chunk):
            if len(cm) > 0:
                mzs_t[i, : len(cm)] = torch.from_numpy(cm)
                ints_t[i, : len(ci)] = torch.from_numpy(ci)
                mask_t[i, : len(cm)] = 1.0
        prec_t = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=device)
        nm_t = torch.tensor([x[3] for x in chunk], dtype=torch.float32, device=device)
        add_t = torch.tensor([x[4] for x in chunk], dtype=torch.long, device=device)
        mode_t = torch.tensor([x[5] for x in chunk], dtype=torch.long, device=device)
        ce_t = torch.tensor([x[6] for x in chunk], dtype=torch.float32, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            fp_logits, spec_emb = model.encode_spectrum(mzs_t, ints_t, mask_t, prec_t, nm_t, add_t, mode_t, ce_t)
        all_probs.append(torch.sigmoid(fp_logits.float()).cpu().numpy())
        all_embs.append(spec_emb.float().cpu().numpy())

    probs_arr = np.vstack(all_probs)
    embs_arr = np.vstack(all_embs)

    # Optional DreaMS foundation-model ensemble branch
    dreams_head = None
    d_probs_arr = None
    d_embs_arr = None
    if (
        dreams_backbone_path is not None
        and dreams_backbone_path.exists()
        and dreams_head_ckpt_path is not None
        and dreams_head_ckpt_path.exists()
    ):
        dreams_bb = load_dreams_torchscript(dreams_backbone_path, device)
        raw_mzs = q_df["ms2_mzs"].tolist()
        raw_ints = q_df["ms2_normalized_intensities"].tolist()
        precs = q_df["precursor_mz"].tolist()
        d_embs_raw = []
        d_bsz = 64 if device.type == "cuda" else 32
        for start in range(0, len(precs), d_bsz):
            end = min(start + d_bsz, len(precs))
            arr = np.stack([spec_to_dreams_array(raw_mzs[i], raw_ints[i], float(precs[i])) for i in range(start, end)])
            d_embs_raw.append(dreams_bb(torch.from_numpy(arr).to(device)).float().cpu())
        dreams_emb_t = torch.cat(d_embs_raw, dim=0).to(device)
        del dreams_bb
        if device.type == "cuda":
            torch.cuda.empty_cache()

        dh_ckpt = torch.load(str(dreams_head_ckpt_path), map_location="cpu", weights_only=False)
        dreams_head = DreaMSFPHead(**dh_ckpt["config"]).to(device).eval()
        dreams_head.load_state_dict(dh_ckpt["model_state"])
        nm_all = torch.tensor([x[3] for x in cleaned], dtype=torch.float32, device=device)
        add_all = torch.tensor([x[4] for x in cleaned], dtype=torch.long, device=device)
        mode_all = torch.tensor([x[5] for x in cleaned], dtype=torch.long, device=device)
        ce_all = torch.tensor([x[6] for x in cleaned], dtype=torch.float32, device=device)
        d_log, d_emb = dreams_head.encode_features(dreams_emb_t, nm_all, add_all, mode_all, ce_all)
        d_probs_arr = torch.sigmoid(d_log).cpu().numpy()
        d_embs_arr = d_emb.cpu().numpy()

    cand_meta = pd.read_parquet(cand_meta_path)
    cand_fps = np.load(cand_fps_path, allow_pickle=False)
    if exclude_val_c23_train_only and "is_val_c23" in cand_meta.columns:
        keep_mask = (
            (cand_meta["in_coconut"] == 1) | (cand_meta["in_pubchemlite"] == 1) | (cand_meta["is_val_c23"] == 0)
        ).to_numpy()
        cand_meta = cand_meta.loc[keep_mask].reset_index(drop=True)
        cand_morg = cand_fps["morgan_packed"][keep_mask]
        cand_macc = cand_fps["maccs_packed"][keep_mask]
    else:
        cand_morg = cand_fps["morgan_packed"]
        cand_macc = cand_fps["maccs_packed"]

    cand_masses = cand_meta["exact_mass"].to_numpy(dtype=np.float64)
    cand_iks = cand_meta["ik14"].tolist()
    cand_smiles = cand_meta["smiles"].tolist()
    in_coco = (
        cand_meta["in_coconut"].to_numpy(dtype=np.float32)
        if "in_coconut" in cand_meta.columns
        else np.zeros(len(cand_masses), dtype=np.float32)
    )

    by_mol: dict[str, list[int]] = defaultdict(list)
    for idx, mid in enumerate(mol_ids):
        by_mol[mid].append(idx)

    rel = tol_ppm * 1e-6
    stage2_by_mol: dict[str, list[tuple[str, str, float]]] = {}
    mol_fp_state: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for mid, idxs in by_mol.items():
        ws = np.array([max(float(min(len(cleaned[i][0]), 20)) / 20.0, 0.1) for i in idxs], dtype=np.float32)
        ws /= ws.sum()
        mean_prob = np.sum(probs_arr[idxs] * ws[:, None], axis=0)
        mean_emb = np.sum(embs_arr[idxs] * ws[:, None], axis=0)
        enorm = np.linalg.norm(mean_emb)
        if enorm > 0:
            mean_emb = mean_emb / enorm
        q_mass = float(np.median([cleaned[i][3] for i in idxs]))

        if d_probs_arr is not None and d_embs_arr is not None:
            d_mp = np.sum(d_probs_arr[idxs] * ws[:, None], axis=0)
            d_me = np.sum(d_embs_arr[idxs] * ws[:, None], axis=0)
            d_me /= max(float(np.linalg.norm(d_me)), 1e-8)
            blend_prob = w_fp * mean_prob + (1.0 - w_fp) * d_mp
        else:
            d_mp, d_me = None, None
            blend_prob = mean_prob

        mol_fp_state[mid] = (blend_prob, mean_emb, q_mass)

        lo = int(np.searchsorted(cand_masses, q_mass * (1.0 - rel), side="left"))
        hi = int(np.searchsorted(cand_masses, q_mass * (1.0 + rel), side="right"))
        if hi <= lo:
            stage2_by_mol[mid] = []
            continue

        morg, macc = unpack_fp_batch(cand_morg[lo:hi], cand_macc[lo:hi])
        cand_fp = np.concatenate([morg, macc], axis=1)
        cand_fp_t = torch.from_numpy(cand_fp).to(device)
        cand_emb = model.encode_molecule(cand_fp_t).float().cpu().numpy()
        ppm_errs = np.abs(q_mass - cand_masses[lo:hi]) / q_mass * 1e6
        sc_fp = score_candidates_from_fp(mean_prob, cand_fp, mean_emb, cand_emb, ppm_errs)

        if dreams_head is not None and d_mp is not None and d_me is not None:
            d_ce = dreams_head.encode_molecule(cand_fp_t).float().cpu().numpy()
            sc_dr = score_candidates_from_fp(d_mp, cand_fp, d_me, d_ce, ppm_errs)
            scores = w_fp * sc_fp + (1.0 - w_fp) * sc_dr
        else:
            scores = sc_fp

        if coconut_bonus > 0.0:
            scores = scores + coconut_bonus * in_coco[lo:hi]

        order = np.argsort(scores)[::-1][:top_k_out]
        stage2_by_mol[mid] = [
            (cand_iks[lo + int(j)], cand_smiles[lo + int(j)], float(scores[j]))
            for j in order
        ]

    return stage2_by_mol, mol_fp_state


@torch.inference_mode()
def run_stage3_predictions(
    query_df: Any,
    denovo_ckpt_path: Path,
    mol_fp_state: dict[str, tuple[np.ndarray, np.ndarray, float]],
    device: torch.device,
    fp_ckpt_path: Optional[Path] = None,
    max_spectra_per_mol: int = 2,
    n_samples: int = 16,
    skip_mol_ids: Optional[set[str]] = None,
) -> dict[str, list[tuple[str, str, float]]]:
    """Generate and FP+CLIP-rerank de novo SMILES candidates for each molecule_id."""
    q_df = _to_pandas(query_df)
    ckpt = torch.load(str(denovo_ckpt_path), map_location="cpu", weights_only=False)
    tok = SmilesRegexTokenizer.from_state_dict(ckpt["tokenizer"])
    cfg = ckpt["config"]
    model = DeNovoSpectrum2Smiles(
        vocab_size=len(tok.itos),
        pad_id=tok.pad_id,
        bos_id=tok.bos_id,
        eos_id=tok.eos_id,
        **cfg,
    ).to(device).eval()
    model.load_state_dict(ckpt["model_state"])

    fp_model = None
    if fp_ckpt_path is not None and fp_ckpt_path.exists():
        f_ckpt = torch.load(str(fp_ckpt_path), map_location="cpu", weights_only=False)
        fp_model = SpectrumFPNet(**f_ckpt["config"]).to(device).eval()
        fp_model.load_state_dict(f_ckpt["model_state"])

    cleaned = _prepare_spec_tensors(q_df)
    mol_ids = q_df["molecule_id"].tolist()
    by_mol: dict[str, list[int]] = defaultdict(list)
    for idx, mid in enumerate(mol_ids):
        if skip_mol_ids and mid in skip_mol_ids:
            continue
        by_mol[mid].append(idx)

    selected_indices: list[int] = []
    for mid, idxs in by_mol.items():
        idxs_sorted = sorted(idxs, key=lambda i: (cleaned[i][4] == 0, len(cleaned[i][0])), reverse=True)
        selected_indices.extend(idxs_sorted[:max_spectra_per_mol])

    pooled: dict[str, dict[str, tuple[float, str]]] = defaultdict(dict)
    bsz = 16
    for start in range(0, len(selected_indices), bsz):
        batch_idx = selected_indices[start : start + bsz]
        chunk = [cleaned[i] for i in batch_idx]
        n = len(chunk)
        max_p = max((len(x[0]) for x in chunk), default=1)
        max_p = max(max_p, 1)

        mzs_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        ints_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        mask_t = torch.zeros((n, max_p), dtype=torch.float32, device=device)
        for i, (cm, ci, *_rest) in enumerate(chunk):
            if len(cm) > 0:
                mzs_t[i, : len(cm)] = torch.from_numpy(cm)
                ints_t[i, : len(ci)] = torch.from_numpy(ci)
                mask_t[i, : len(cm)] = 1.0

        prec_t = torch.tensor([x[2] for x in chunk], dtype=torch.float32, device=device)
        nm_t = torch.tensor([x[3] for x in chunk], dtype=torch.float32, device=device)
        add_t = torch.tensor([x[4] for x in chunk], dtype=torch.long, device=device)
        mode_t = torch.tensor([x[5] for x in chunk], dtype=torch.long, device=device)
        ce_t = torch.tensor([x[6] for x in chunk], dtype=torch.float32, device=device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            seqs, lps = model.generate(
                mzs_t, ints_t, mask_t, prec_t, nm_t, add_t, mode_t, ce_t,
                n_samples=n_samples, max_new_tokens=110, temperature=0.85, top_k=24,
            )

        seqs_np = seqs.cpu().numpy()
        lps_np = lps.cpu().numpy()
        for local_i, orig_i in enumerate(batch_idx):
            mid = mol_ids[orig_i]
            _, _, q_mass = mol_fp_state[mid]
            for s_i in range(n_samples):
                raw_smi = tok.decode(seqs_np[local_i, s_i].tolist())
                canon = canonicalize_smiles(raw_smi)
                if canon is None:
                    continue
                ik14 = smiles_to_inchikey14(canon, tautomer_canon=True)
                if ik14 is None:
                    continue
                gm = exact_neutral_mass(canon) or 0.0
                dm = abs(gm - q_mass)
                mass_bonus = float(np.exp(-0.5 * (dm / 0.05) ** 2))
                raw_score = mass_bonus + 0.015 * float(lps_np[local_i, s_i])
                prev = pooled[mid].get(ik14)
                if prev is None or raw_score > prev[0]:
                    pooled[mid][ik14] = (raw_score, canon)

    stage3_by_mol: dict[str, list[tuple[str, str, float]]] = {}
    for mid in by_mol:
        items = list(pooled.get(mid, {}).items())
        if not items:
            stage3_by_mol[mid] = []
            continue
        pred_probs, mean_emb, q_mass = mol_fp_state[mid]
        fps, ppm_errs, valid_items = [], [], []
        for ik14, (raw_sc, canon) in items:
            fp_res = compute_mol_fp_and_maccs(canon)
            if fp_res is None:
                continue
            morg, macc = unpack_fp_batch(fp_res[0][None, :], fp_res[1][None, :])
            fps.append(np.concatenate([morg, macc], axis=1)[0])
            gm = exact_neutral_mass(canon) or 0.0
            ppm_errs.append(abs(gm - q_mass) / max(q_mass, 1.0) * 1e6)
            valid_items.append((ik14, canon, raw_sc))

        if not valid_items:
            stage3_by_mol[mid] = []
            continue

        cand_fp = np.vstack(fps)
        cand_emb = (
            fp_model.encode_molecule(torch.from_numpy(cand_fp).to(device)).float().cpu().numpy()
            if fp_model is not None
            else None
        )
        ppm_arr = np.asarray(ppm_errs, dtype=np.float32)
        fp_scores = score_candidates_from_fp(pred_probs, cand_fp, mean_emb, cand_emb, None)
        mass_gate = np.exp(-0.5 * (ppm_arr / 25.0) ** 2)
        cands = []
        for idx, (ik14, canon, raw_sc) in enumerate(valid_items):
            final_sc = float(fp_scores[idx]) * (0.30 + 0.70 * float(mass_gate[idx])) + 0.05 * float(mass_gate[idx])
            cands.append((ik14, canon, final_sc))
        cands.sort(key=lambda x: x[2], reverse=True)
        stage3_by_mol[mid] = cands[:25]
    return stage3_by_mol


def run_full_inference(
    train_parquet_path: Path,
    test_parquet_path: Path,
    sample_sub_path: Path,
    output_csv_path: Path,
    fp_ckpt_path: Path,
    cand_meta_path: Path,
    cand_fps_path: Path,
    struct_table_path: Path,
    denovo_ckpt_path: Optional[Path] = None,
    dreams_backbone_path: Optional[Path] = None,
    dreams_head_ckpt_path: Optional[Path] = None,
    w_fp: float = 0.80,
    s1_high_thresh: float = 0.82,
    s1_mid_thresh: float = 0.65,
    s1_top_k_when_high: int = 1,
    s1_bonus: float = 0.15,
    s3_offset: float = -0.08,
    s3_reserve: int = 2,
    coconut_bonus: float = 0.015,
) -> pd.DataFrame:
    """Run full 3-stage offline pipeline and write validated Kaggle submission CSV."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_df = pd.read_parquet(test_parquet_path)
    sample_sub = pd.read_csv(sample_sub_path)

    q_masses = [
        infer_neutral_mass(float(m), a)
        for m, a in zip(test_df["precursor_mz"].tolist(), test_df["adduct"].tolist())
    ]

    spec_index = load_mass_filtered_reference_index(
        train_parquet_path=train_parquet_path,
        query_masses=q_masses,
        struct_table_path=struct_table_path,
        tol_ppm=25.0,
        max_lib_ppm_err=40.0,
    )

    stage1 = retrieve_class1_candidates(test_df, spec_index, tol_ppm=25.0)
    stage2, mol_fp_state = run_stage2_predictions(
        test_df,
        fp_ckpt_path,
        cand_meta_path,
        cand_fps_path,
        device=device,
        tol_ppm=25.0,
        coconut_bonus=coconut_bonus,
        dreams_backbone_path=dreams_backbone_path,
        dreams_head_ckpt_path=dreams_head_ckpt_path,
        w_fp=w_fp,
    )

    # Skip slow Stage 3 generation on high-confidence Stage 1 hits when running on CPU
    skip_mols = (
        {m for m, cands in stage1.items() if cands and cands[0][2] >= s1_high_thresh}
        if device.type == "cpu"
        else None
    )
    n_samples_s3 = 12 if device.type == "cpu" else 16
    max_spec_s3 = 1 if device.type == "cpu" else 2
    stage3 = (
        run_stage3_predictions(
            test_df,
            denovo_ckpt_path,
            mol_fp_state,
            device=device,
            fp_ckpt_path=fp_ckpt_path,
            max_spectra_per_mol=max_spec_s3,
            n_samples=n_samples_s3,
            skip_mol_ids=skip_mols,
        )
        if denovo_ckpt_path is not None and denovo_ckpt_path.exists()
        else None
    )

    fused = blend_ranked_candidates(
        stage1_by_mol=stage1,
        stage2_by_mol=stage2,
        stage3_by_mol=stage3,
        s1_high_thresh=s1_high_thresh,
        s1_mid_thresh=s1_mid_thresh,
        s1_top_k_when_high=s1_top_k_when_high,
        s1_bonus=s1_bonus,
        s3_offset=s3_offset,
        s3_reserve=s3_reserve,
        max_candidates=25,
    )
    sub_df = format_submission(sample_sub, fused, k=25)
    validate_submission_df(sub_df, sample_sub, check_rdkit=True)
    sub_df.to_csv(output_csv_path, index=False)
    return sub_df
