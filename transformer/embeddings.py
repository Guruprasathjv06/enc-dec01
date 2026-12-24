"""Character and language-token embedding layer."""

from __future__ import annotations

import math
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Learned token embedding scaled by sqrt(d_model) per Vaswani et al. (2017)."""

    def __init__(self, vocab_size: int, d_model: int, pad_idx: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model**-0.5)
        if pad_idx is not None:
            with torch.no_grad():
                self.embedding.weight[pad_idx].zero_()
        self.d_model = d_model
        self.scale = math.sqrt(d_model)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Map token IDs [batch, seq_len] -> scaled embeddings [batch, seq_len, d_model]."""
        return self.embedding(tokens) * self.scale
