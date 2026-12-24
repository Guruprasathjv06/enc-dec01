"""Scaled dot-product and multi-head attention implemented from scratch."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn


class ScaledDotProductAttention(nn.Module):
    """Computes Attention(Q, K, V) = Softmax(QK^T / sqrt(d_k)) V."""

    def __init__(self, dropout: float = 0.1) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [batch, heads, q_len, d_k]
            key:   [batch, heads, k_len, d_k]
            value: [batch, heads, k_len, d_v]
            mask:  broadcastable boolean tensor where True = attend, False = mask out.

        Returns:
            context: [batch, heads, q_len, d_v]
            attn_weights: [batch, heads, q_len, k_len]
        """
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights_dropped = self.dropout(attn_weights)
        context = torch.matmul(attn_weights_dropped, value)
        return context, attn_weights


class MultiHeadAttention(nn.Module):
    """Multi-head attention with explicit Q, K, V, and output linear projections."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.size()
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            query: [batch, q_len, d_model]
            key:   [batch, k_len, d_model]
            value: [batch, k_len, d_model]
            mask:  broadcastable boolean mask [batch, 1, q_len_or_1, k_len]

        Returns:
            output: [batch, q_len, d_model]
            attn_weights: [batch, num_heads, q_len, k_len]
        """
        q = self._split_heads(self.w_q(query))
        k = self._split_heads(self.w_k(key))
        v = self._split_heads(self.w_v(value))

        context, attn_weights = self.attention(q, k, v, mask=mask)
        output = self.w_o(self._combine_heads(context))
        return output, attn_weights
