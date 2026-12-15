"""Stage 3 (Class 3): Mass- and adduct-conditioned De Novo SMILES Transformer."""

import math
import re
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.fp_model import ADDUCT_VOCAB, SinusoidalMassEncoder

# Standard regex capturing multi-character SMILES atoms, brackets, and ring closures
_SMILES_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\\\|\/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<s>"
EOS_TOKEN = "</s>"
UNK_TOKEN = "<unk>"


class SmilesRegexTokenizer:
    """Compact chemical-token SMILES tokenizer with fixed special IDs."""

    def __init__(self, vocab: Optional[list[str]] = None):
        if vocab is None:
            base = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
            common = [
                "C", "c", "N", "n", "O", "o", "S", "s", "P", "F", "Cl", "Br", "I",
                "(", ")", "=", "#", "-", "+", "/", "\\",
                "1", "2", "3", "4", "5", "6", "7", "8", "9", "%10", "%11", "%12",
                "[nH]", "[O-]", "[N+]", "[N-]", "[S+]", "[P+]", "[n+]", "[o+]",
            ]
            vocab = base + common
        self.itos = list(vocab)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.bos_id = self.stoi[BOS_TOKEN]
        self.eos_id = self.stoi[EOS_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]

    @classmethod
    def fit(cls, smiles_list: list[str], min_freq: int = 5) -> "SmilesRegexTokenizer":
        from collections import Counter

        counts: Counter[str] = Counter()
        for smi in smiles_list:
            counts.update(_SMILES_REGEX.findall(smi))
        vocab = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]
        for tok, cnt in counts.most_common():
            if cnt >= min_freq and tok not in vocab:
                vocab.append(tok)
        return cls(vocab=vocab)

    def encode(self, smiles: str) -> list[int]:
        tokens = _SMILES_REGEX.findall(smiles)
        return [self.bos_id] + [self.stoi.get(t, self.unk_id) for t in tokens] + [self.eos_id]

    def decode(self, ids: list[int]) -> str:
        parts = []
        for idx in ids:
            if idx == self.eos_id:
                break
            if idx in (self.pad_id, self.bos_id):
                continue
            tok = self.itos[idx] if 0 <= idx < len(self.itos) else ""
            if tok == UNK_TOKEN:
                return ""
            parts.append(tok)
        return "".join(parts)

    def state_dict(self) -> dict:
        return {"itos": self.itos}

    @classmethod
    def from_state_dict(cls, state: dict) -> "SmilesRegexTokenizer":
        return cls(vocab=state["itos"])


class DeNovoSpectrum2Smiles(nn.Module):
    """Compact adduct- and mass-conditioned Transformer for de novo SMILES generation."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int = 0,
        bos_id: int = 1,
        eos_id: int = 2,
        d_model: int = 384,
        n_heads: int = 6,
        n_enc_layers: int = 4,
        n_dec_layers: int = 4,
        dropout: float = 0.1,
        max_smiles_len: int = 160,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.d_model = d_model
        self.max_smiles_len = max_smiles_len

        self.sin_enc = SinusoidalMassEncoder(sin_dim=128)
        self.peak_proj = nn.Sequential(
            nn.Linear(259, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.adduct_emb = nn.Embedding(len(ADDUCT_VOCAB), 32)
        self.mode_emb = nn.Embedding(3, 16)
        self.ce_proj = nn.Linear(1, 16)
        self.meta_proj = nn.Sequential(
            nn.Linear(128 + 32 + 16 + 16, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_model)

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_smiles_len, d_model)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def encode_memory(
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
        tokens = torch.cat([meta_token, peak_tokens], dim=1)
        valid_mask = torch.cat(
            [torch.ones((mzs.shape[0], 1), dtype=torch.bool, device=mzs.device), peak_mask > 0],
            dim=1,
        )
        memory = self.enc_norm(self.encoder(tokens, src_key_padding_mask=~valid_mask))
        return memory, valid_mask

    def decode_logits(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        memory_valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len = tgt_ids.shape
        pos = torch.arange(seq_len, device=tgt_ids.device).unsqueeze(0).expand(bsz, -1)
        tgt = self.tok_emb(tgt_ids) + self.pos_emb(pos)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(seq_len, device=tgt_ids.device, dtype=torch.bool)
        tgt_pad = tgt_ids == self.pad_id
        dec = self.decoder(
            tgt=tgt,
            memory=memory,
            tgt_mask=causal_mask,
            tgt_key_padding_mask=tgt_pad,
            memory_key_padding_mask=~memory_valid_mask,
        )
        return self.lm_head(self.dec_norm(dec))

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
        smiles_ids: torch.Tensor,
    ) -> torch.Tensor:
        memory, valid_mask = self.encode_memory(
            mzs, intensities, peak_mask, precursor_mz, neutral_mass, adduct_id, mode_id, log_ce
        )
        inp = smiles_ids[:, :-1]
        tgt = smiles_ids[:, 1:]
        logits = self.decode_logits(inp, memory, valid_mask)
        return F.cross_entropy(
            logits.reshape(-1, self.vocab_size),
            tgt.reshape(-1),
            ignore_index=self.pad_id,
            label_smoothing=0.05,
        )

    @torch.inference_mode()
    def generate(
        self,
        mzs: torch.Tensor,
        intensities: torch.Tensor,
        peak_mask: torch.Tensor,
        precursor_mz: torch.Tensor,
        neutral_mass: torch.Tensor,
        adduct_id: torch.Tensor,
        mode_id: torch.Tensor,
        log_ce: torch.Tensor,
        n_samples: int = 16,
        max_new_tokens: int = 110,
        temperature: float = 0.85,
        top_k: int = 24,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Generate candidate token sequences (first sample greedy, remaining top-k sampled)."""
        memory, valid_mask = self.encode_memory(
            mzs, intensities, peak_mask, precursor_mz, neutral_mass, adduct_id, mode_id, log_ce
        )
        bsz, mem_len, dim = memory.shape
        mem_exp = memory.unsqueeze(1).expand(-1, n_samples, -1, -1).reshape(bsz * n_samples, mem_len, dim)
        mask_exp = valid_mask.unsqueeze(1).expand(-1, n_samples, -1).reshape(bsz * n_samples, mem_len)

        seq = torch.full((bsz * n_samples, 1), self.bos_id, dtype=torch.long, device=mzs.device)
        logprobs = torch.zeros(bsz * n_samples, dtype=torch.float32, device=mzs.device)
        finished = torch.zeros(bsz * n_samples, dtype=torch.bool, device=mzs.device)

        is_greedy = torch.zeros(bsz * n_samples, dtype=torch.bool, device=mzs.device)
        is_greedy[::n_samples] = True

        max_steps = min(max_new_tokens, self.max_smiles_len - 1)
        for _ in range(max_steps):
            logits = self.decode_logits(seq, mem_exp, mask_exp)[:, -1, :]
            raw_lp = F.log_softmax(logits, dim=-1)

            scaled = logits / max(temperature, 1e-3)
            if top_k > 0 and top_k < scaled.shape[-1]:
                top_vals, _ = torch.topk(scaled, k=top_k, dim=-1)
                scaled = scaled.masked_fill(scaled < top_vals[:, -1:], float("-inf"))
            probs = F.softmax(scaled, dim=-1)
            sampled = torch.multinomial(probs, num_samples=1).squeeze(-1)
            greedy = torch.argmax(logits, dim=-1)
            next_tok = torch.where(is_greedy, greedy, sampled)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.eos_id), next_tok)

            tok_lp = raw_lp.gather(1, next_tok.unsqueeze(-1)).squeeze(-1)
            logprobs = logprobs + torch.where(finished, torch.zeros_like(tok_lp), tok_lp)
            finished = finished | (next_tok == self.eos_id)
            seq = torch.cat([seq, next_tok.unsqueeze(-1)], dim=1)
            if torch.all(finished):
                break

        return seq.reshape(bsz, n_samples, -1), logprobs.reshape(bsz, n_samples)
