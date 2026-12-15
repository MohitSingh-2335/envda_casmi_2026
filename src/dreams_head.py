"""Stage 2B: Pretrained DreaMS foundation-model embedding + FP/CLIP residual head."""

import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fp_model import ADDUCT_VOCAB, SinusoidalMassEncoder


def spec_to_dreams_array(
    mzs: np.ndarray,
    intensities: np.ndarray,
    precursor_mz: float,
    max_peaks: int = 100,
    max_mz: float = 1000.0,
    prec_intens: float = 1.1,
) -> np.ndarray:
    """Format an MS/MS spectrum into DreaMS TorchScript input shape (101, 2)."""
    mz = np.asarray(mzs, dtype=np.float32)
    it = np.asarray(intensities, dtype=np.float32)
    arr = np.zeros((max_peaks + 1, 2), dtype=np.float32)
    arr[0, 0] = float(min(precursor_mz, max_mz))
    arr[0, 1] = float(prec_intens)
    if len(mz) == 0 or len(it) == 0:
        return arr

    max_i = float(np.max(it))
    if max_i <= 0.0:
        return arr
    it = it / max_i

    keep = (mz > 0.0) & (mz <= precursor_mz + 2.0) & (mz <= max_mz) & (it > 0.0)
    mz = mz[keep]
    it = it[keep]
    if len(mz) == 0:
        return arr

    if len(mz) > max_peaks:
        top = np.argpartition(it, -max_peaks)[-max_peaks:]
        mz = mz[top]
        it = it[top]

    order = np.argsort(mz)
    n = len(order)
    arr[1 : 1 + n, 0] = mz[order]
    arr[1 : 1 + n, 1] = it[order]
    return arr


def load_dreams_torchscript(ckpt_path: str | Path, device: torch.device) -> torch.jit.ScriptModule:
    """Load pretrained DreaMS TorchScript backbone and patch hardcoded _device attributes."""
    model = torch.jit.load(str(ckpt_path), map_location=device).eval()
    for mod in model.modules():
        if hasattr(mod, "_device"):
            setattr(mod, "_device", device)
    return model


class _ResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DreaMSFPHead(nn.Module):
    """Residual MLP + CLIP projector mapping 1024-d DreaMS embeddings to Morgan+MACCS."""

    def __init__(
        self,
        dreams_dim: int = 1024,
        hidden_dim: int = 768,
        proj_dim: int = 256,
        dropout: float = 0.15,
        morgan_dim: int = 2048,
        maccs_dim: int = 167,
    ):
        super().__init__()
        self.sin_enc = SinusoidalMassEncoder(sin_dim=128)
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), 32)
        self.mode_emb = nn.Embedding(3, 16)
        self.ce_proj = nn.Linear(1, 16)

        in_dim = dreams_dim + 128 + 32 + 16 + 16
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.Sequential(
            _ResBlock(hidden_dim, dropout=dropout),
            _ResBlock(hidden_dim, dropout=dropout),
        )
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.fp_head = nn.Linear(hidden_dim, morgan_dim + maccs_dim)
        self.spec_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, proj_dim),
        )
        self.mol_proj = nn.Sequential(
            nn.Linear(morgan_dim + maccs_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, proj_dim),
        )
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_features(
        self,
        dreams_emb: torch.Tensor,
        neutral_mass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        log_ce: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat(
            [
                F.normalize(dreams_emb, dim=-1),
                self.sin_enc(neutral_mass),
                self.adduct_emb(adduct_id),
                self.mode_emb(mode_id),
                self.ce_proj(log_ce.unsqueeze(-1)),
            ],
            dim=-1,
        )
        h = self.out_norm(self.blocks(self.in_proj(x)))
        return self.fp_head(h), F.normalize(self.spec_proj(h), dim=-1)

    def encode_molecule(self, fp_binary: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.mol_proj(fp_binary), dim=-1)

    def forward(
        self,
        dreams_emb: torch.Tensor,
        neutral_mass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        log_ce: torch.Tensor,
        target_fp: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        fp_logits, spec_emb = self.encode_features(dreams_emb, neutral_mass, adduct_id, mode_id, log_ce)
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
