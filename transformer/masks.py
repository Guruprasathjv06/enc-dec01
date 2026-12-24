"""Attention mask utilities for the custom Transformer."""

from __future__ import annotations

import torch


def create_src_padding_mask(src: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """Create boolean mask [batch, 1, 1, src_len] where True marks non-pad tokens."""
    return (src != pad_idx).unsqueeze(1).unsqueeze(2)


def create_tgt_padding_mask(tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """Create boolean mask [batch, 1, 1, tgt_len] where True marks non-pad tokens."""
    return (tgt != pad_idx).unsqueeze(1).unsqueeze(2)


def create_causal_mask(seq_len: int, device: torch.device | str | None = None) -> torch.Tensor:
    """Create lower-triangular causal mask [1, 1, seq_len, seq_len] where True allows attention."""
    mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=device))
    return mask.unsqueeze(0).unsqueeze(0)


def create_tgt_mask(tgt: torch.Tensor, pad_idx: int = 0) -> torch.Tensor:
    """Combine target padding mask and causal mask -> [batch, 1, tgt_len, tgt_len]."""
    tgt_pad_mask = create_tgt_padding_mask(tgt, pad_idx=pad_idx)
    causal_mask = create_causal_mask(tgt.size(1), device=tgt.device)
    return tgt_pad_mask & causal_mask
