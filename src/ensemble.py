"""Stage 3 & Unified Ranker: Multi-stage candidate fusion and InChIKey14 deduplication."""

from collections import defaultdict
from typing import Mapping

from src.chemistry import canonicalize_smiles, smiles_to_inchikey14


def blend_ranked_candidates(
    stage1_by_mol: Mapping[str, list[tuple[str, str, float]]],
    stage2_by_mol: Mapping[str, list[tuple[str, str, float]]],
    stage3_by_mol: Mapping[str, list[tuple[str, str, float]]] | None = None,
    s1_high_thresh: float = 0.82,
    s1_mid_thresh: float = 0.65,
    s1_top_k_when_high: int = 1,
    s1_bonus: float = 0.15,
    s3_offset: float = -0.08,
    s3_reserve: int = 2,
    max_candidates: int = 25,
    fallback_smiles: str = "CCO",
) -> dict[str, list[str]]:
    """Fuse Stage 1 (spectral), Stage 2 (structure DB), and Stage 3 (de novo) predictions.

    Inputs per molecule are lists of (taut_ik14, smiles, score) sorted descending.
    Returns molecule_id -> deduplicated list of <= 25 canonical SMILES.
    """
    stage3_by_mol = stage3_by_mol or {}
    all_mols = set(stage1_by_mol.keys()) | set(stage2_by_mol.keys()) | set(stage3_by_mol.keys())
    fused: dict[str, list[str]] = {}

    for mol_id in all_mols:
        s1 = stage1_by_mol.get(mol_id, [])
        s2 = stage2_by_mol.get(mol_id, [])
        s3 = stage3_by_mol.get(mol_id, [])

        s1_best = s1[0][2] if s1 else 0.0
        ordered: list[str] = []
        seen_ik: set[str] = set()

        def _append_list(cands: list[tuple[str, str, float]], limit: int | None = None) -> None:
            added = 0
            for ik14, smi, _ in cands:
                if len(ordered) >= max_candidates:
                    return
                if limit is not None and added >= limit:
                    return
                canon = canonicalize_smiles(smi)
                if canon is None:
                    continue
                true_ik = ik14 or smiles_to_inchikey14(canon, tautomer_canon=True)
                if not true_ik or true_ik in seen_ik:
                    continue
                seen_ik.add(true_ik)
                ordered.append(canon)
                added += 1

        # Unified Stage 2 + Stage 3 pool + optional Stage 1 additive evidence
        merged_s23_map: dict[str, tuple[str, str, float]] = {}
        for ik14, smi, sc in s2:
            if ik14 not in merged_s23_map or sc > merged_s23_map[ik14][2]:
                merged_s23_map[ik14] = (ik14, smi, sc)
        for ik14, smi, sc in s3:
            adj_sc = sc + s3_offset
            # Small synergy bonus if Stage 3 independently generated a Stage 2 candidate!
            if ik14 in merged_s23_map:
                old = merged_s23_map[ik14]
                merged_s23_map[ik14] = (ik14, old[1], max(old[2], adj_sc) + 0.08)
            else:
                merged_s23_map[ik14] = (ik14, smi, adj_sc)
        if s1_bonus > 0.0:
            for ik14, smi, sc in s1[:10]:
                if ik14 in merged_s23_map:
                    old = merged_s23_map[ik14]
                    merged_s23_map[ik14] = (ik14, old[1], old[2] + s1_bonus * sc)
                else:
                    merged_s23_map[ik14] = (ik14, smi, s1_bonus * sc)
        merged_s23 = sorted(merged_s23_map.values(), key=lambda x: x[2], reverse=True)

        if s1_best >= s1_high_thresh:
            _append_list(s1, limit=s1_top_k_when_high)
            _append_list(merged_s23, limit=max_candidates - len(ordered))
            _append_list(s1, limit=max_candidates - len(ordered))
        elif s1_best >= s1_mid_thresh:
            _append_list(s1, limit=1)
            _append_list(merged_s23, limit=max_candidates - len(ordered))
            _append_list(s1, limit=max_candidates - len(ordered))
        else:
            cap_main = max_candidates - min(len(s3), s3_reserve) if s3_reserve > 0 and s3 else max_candidates
            _append_list(merged_s23, limit=cap_main)
            _append_list(s3, limit=max_candidates - len(ordered))
            _append_list(merged_s23, limit=max_candidates - len(ordered))
            _append_list(s1, limit=max_candidates - len(ordered))

        if not ordered:
            ordered = [fallback_smiles]
        fused[mol_id] = ordered[:max_candidates]

    return fused
