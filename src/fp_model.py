"""Stage 2 (Class 2): Spectrum-to-Fingerprint & Contrastive Structure Retrieval."""

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

from src.chemistry import ADDUCT_DELTAS

ADDUCT_VOCAB = sorted(ADDUCT_DELTAS.keys()) + ["<UNK>"]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_VOCAB)}

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def compute_mol_fp_and_maccs(smiles: str) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Return packed uint8 arrays for Morgan-2048 (256 bytes) and MACCS-167 (21 bytes)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    morgan_arr = _MORGAN_GEN.GetFingerprintAsNumPy(mol).astype(np.uint8)
    maccs_bv = MACCSkeys.GenMACCSKeys(mol)
    maccs_arr = np.zeros(167, dtype=np.uint8)
    for idx in maccs_bv.GetOnBits():
        maccs_arr[idx] = 1
    return np.packbits(morgan_arr), np.packbits(maccs_arr)


def unpack_fp_batch(packed_morgan: np.ndarray, packed_maccs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack uint8 bit-packed fingerprints back to float32 binary matrices."""
    morg = np.unpackbits(packed_morgan, axis=1)[:, :2048].astype(np.float32)
    macc = np.unpackbits(packed_maccs, axis=1)[:, :167].astype(np.float32)
    return morg, macc


def encode_adduct_id(adduct: str) -> int:
    return ADDUCT_TO_ID.get(adduct, ADDUCT_TO_ID["<UNK>"])


def extract_collision_energy_scalar(ce_val) -> float:
    """Convert scalar or list collision_energy_ev into a single float (defaults to 35.0 eV)."""
    if ce_val is None:
        return 35.0
    if isinstance(ce_val, (int, float)):
        v = float(ce_val)
        return v if math.isfinite(v) and v > 0 else 35.0
    try:
        arr = [float(x) for x in ce_val if x is not None and math.isfinite(float(x)) and float(x) > 0]
        return float(np.mean(arr)) if arr else 35.0
    except TypeError:
        return 35.0


class SinusoidalMassEncoder(nn.Module):
    """Multi-scale sinusoidal embedding for m/z and neutral-loss values."""

    def __init__(self, sin_dim: int = 128, mz_log_lims: tuple[float, float] = (-2.5, 3.2)):
        super().__init__()
        half = sin_dim // 2
        wavelength = torch.pow(
            10.0,
            (mz_log_lims[1] - mz_log_lims[0]) * torch.linspace(0.0, 1.0, half) + mz_log_lims[0],
        )
        self.register_buffer("freq", 2.0 * math.pi / wavelength)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        omega = x.unsqueeze(-1) * self.freq.view(*([1] * x.ndim), -1)
        return torch.cat([torch.sin(omega), torch.cos(omega)], dim=-1)


class SpectrumFPNet(nn.Module):
    """Transformer encoder predicting Morgan-2048 + MACCS-167 and contrastive embedding."""

    def __init__(
        self,
        d_model: int = 384,
        n_heads: int = 6,
        n_layers: int = 4,
        dropout: float = 0.1,
        proj_dim: int = 256,
        morgan_dim: int = 2048,
        maccs_dim: int = 167,
    ):
        super().__init__()
        self.sin_enc = SinusoidalMassEncoder(sin_dim=128)
        # Peak input: sin(mz) [128] + sin(neutral_loss) [128] + [sqrt_int, mz/1000, nl/1000] [3]
        self.peak_proj = nn.Sequential(
            nn.Linear(259, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Precursor / metadata token: sin(neutral_mass) [128] + adduct [32] + mode [16] + log_ce [16]
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), 32)
        self.mode_emb = nn.Embedding(3, 16)
        self.ce_proj = nn.Linear(1, 16)
        self.meta_proj = nn.Sequential(
            nn.Linear(128 + 32 + 16 + 16, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

        self.fp_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, morgan_dim + maccs_dim),
        )
        self.spec_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )
        self.mol_proj = nn.Sequential(
            nn.Linear(morgan_dim + maccs_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.morgan_dim = morgan_dim
        self.maccs_dim = maccs_dim

    def encode_spectrum(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        neutral_mass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        log_ce: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode MS/MS peaks + precursor metadata into FP logits and contrastive embedding."""
        nl = torch.clamp(precursor_mz.unsqueeze(1) - mzs, min=0.0) * peak_mask
        peak_feats = torch.cat(
            [
                self.sin_enc(mzs),
                self.sin_enc(nl),
                intensities.unsqueeze(-1),
                (mzs / 1000.0).unsqueeze(-1),
                (nl / 1000.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        peak_tokens = self.peak_proj(peak_feats)

        meta_feats = torch.cat(
            [
                self.sin_enc(neutral_mass),
                self.adduct_emb(adduct_id),
                self.mode_emb(mode_id),
                self.ce_proj(log_ce.unsqueeze(-1)),
            ],
            dim=-1,
        )
        meta_token = self.meta_proj(meta_feats).unsqueeze(1)
        bsz = mzs.shape[0]
        cls_tokens = self.cls_token.expand(bsz, -1, -1)

        tokens = torch.cat([cls_tokens, meta_token, peak_tokens], dim=1)
        prefix_mask = torch.ones((bsz, 2), dtype=torch.bool, device=mzs.device)
        full_valid = torch.cat([prefix_mask, peak_mask > 0], dim=1)

        encoded = self.norm(self.encoder(tokens, src_key_padding_mask=~full_valid))
        cls_out = encoded[:, 0, :]

        # Masked mean pool over valid peak tokens (index 2:)
        p_weights = peak_mask.unsqueeze(-1).float()
        mean_out = (encoded[:, 2:, :] * p_weights).sum(dim=1) / torch.clamp(p_weights.sum(dim=1), min=1.0)
        rep = torch.cat([cls_out, mean_out], dim=-1)

        fp_logits = self.fp_head(rep)
        spec_emb = F.normalize(self.spec_proj(rep), dim=-1)
        return fp_logits, spec_emb

    def encode_molecule(self, fp_binary: torch.Tensor) -> torch.Tensor:
        """Project binary [Morgan-2048 || MACCS-167] vector into L2-normalized embedding."""
        return F.normalize(self.mol_proj(fp_binary), dim=-1)

    def forward(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        neutral_mass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        log_ce: torch.Tensor,
        target_fp: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        fp_logits, spec_emb = self.encode_spectrum(
            mzs, intensities, peak_mask, precursor_mz, neutral_mass, adduct_id, mode_id, log_ce
        )
        out = {"fp_logits": fp_logits, "spec_emb": spec_emb}
        if target_fp is not None:
            bce_loss = F.binary_cross_entropy_with_logits(fp_logits, target_fp)
            mol_emb = self.encode_molecule(target_fp)
            scale = torch.clamp(self.logit_scale.exp(), max=50.0)
            logits_sim = scale * (spec_emb @ mol_emb.T)
            labels = torch.arange(logits_sim.shape[0], device=logits_sim.device)
            clip_loss = 0.5 * (
                F.cross_entropy(logits_sim, labels) + F.cross_entropy(logits_sim.T, labels)
            )
            out["bce_loss"] = bce_loss
            out["clip_loss"] = clip_loss
            out["loss"] = bce_loss + 0.15 * clip_loss
        return out


def score_candidates_from_fp(
    pred_probs: np.ndarray,
    cand_fp: np.ndarray,
    pred_emb: Optional[np.ndarray] = None,
    cand_emb: Optional[np.ndarray] = None,
    cand_ppm_errs: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Rank mass-filtered candidate molecules via soft Tanimoto, cosine, Bernoulli log-odds, CLIP sim, and mass prior."""
    inter = cand_fp @ pred_probs
    union = cand_fp.sum(axis=1) + pred_probs.sum() - inter
    tanimoto = inter / np.maximum(union, 1e-6)

    pred_norm = np.linalg.norm(pred_probs) + 1e-8
    cand_norm = np.linalg.norm(cand_fp, axis=1) + 1e-8
    fp_cos = inter / (cand_norm * pred_norm)

    p_clip = np.clip(pred_probs, 1e-4, 1.0 - 1e-4)
    bern = cand_fp @ np.log(p_clip) + (1.0 - cand_fp) @ np.log(1.0 - p_clip)
    bern_z = (bern - bern.mean()) / (bern.std() + 1e-6) if len(bern) > 1 else np.zeros_like(bern)

    score = 0.40 * tanimoto + 0.15 * fp_cos + 0.025 * bern_z
    if pred_emb is not None and cand_emb is not None:
        clip_sim = cand_emb @ pred_emb
        score = score + 0.90 * clip_sim

    if cand_ppm_errs is not None:
        mass_prior = np.exp(-0.5 * (cand_ppm_errs / 6.0) ** 2)
        score = score * (0.90 + 0.10 * mass_prior)
    return score
