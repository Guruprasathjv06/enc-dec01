"""Custom Transformer Encoder implemented from scratch."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from transformer.attention import MultiHeadAttention
from transformer.embeddings import TokenEmbedding
from transformer.positional_encoding import SinusoidalPositionalEncoding


class PositionwiseFeedForward(nn.Module):
    """Two-layer position-wise feed-forward network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.activation(self.fc1(x))))


class EncoderLayer(nn.Module):
    """Single Transformer Encoder block (Multi-Head Self-Attention + FFN)."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Pre-LN residual self-attention
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.self_attn(norm_x, norm_x, norm_x, mask=src_mask)
        x = x + self.dropout1(attn_out)

        # Pre-LN residual feed-forward
        ffn_out = self.ffn(self.norm2(x))
        x = x + self.dropout2(ffn_out)
        return x, attn_weights


class TransformerEncoder(nn.Module):
    """Stack of custom Transformer Encoder layers."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        num_heads: int,
        num_layers: int,
        d_ff: int,
        max_len: int = 128,
        dropout: float = 0.1,
        pad_idx: int = 0,
        shared_embedding: Optional[TokenEmbedding] = None,
    ) -> None:
        super().__init__()
        self.embedding = (
            shared_embedding
            if shared_embedding is not None
            else TokenEmbedding(vocab_size=vocab_size, d_model=d_model, pad_idx=pad_idx)
        )
        self.positional_encoding = SinusoidalPositionalEncoding(
            d_model=d_model, max_len=max_len, dropout=dropout
        )
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        src: torch.Tensor,
        src_mask: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], Optional[Dict[str, Any]]]:
        tok_emb = self.embedding(src)
        pos_enc = self.positional_encoding.get_encoding_slice(src.size(1))
        x = self.positional_encoding(tok_emb)

        attentions: List[torch.Tensor] = []
        layer_outputs: List[torch.Tensor] = []

        for layer in self.layers:
            x, attn_weights = layer(x, src_mask=src_mask)
            if return_attentions:
                attentions.append(attn_weights)
            if return_intermediates:
                layer_outputs.append(x)

        x = self.final_norm(x)

        intermediates: Optional[Dict[str, Any]] = None
        if return_intermediates:
            intermediates = {
                "token_embeddings": tok_emb,
                "positional_encoding": pos_enc,
                "embedded_with_pos": x if not layer_outputs else layer_outputs[0],
                "layer_outputs": layer_outputs,
                "encoder_output": x,
            }

        return x, attentions, intermediates
