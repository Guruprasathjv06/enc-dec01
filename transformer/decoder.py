"""Custom Transformer Decoder implemented from scratch."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from transformer.attention import MultiHeadAttention
from transformer.embeddings import TokenEmbedding
from transformer.encoder import PositionwiseFeedForward
from transformer.positional_encoding import SinusoidalPositionalEncoding


class DecoderLayer(nn.Module):
    """Single Transformer Decoder block with masked self-attention, cross-attention, and FFN."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.cross_attn = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ffn = PositionwiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(p=dropout)
        self.dropout2 = nn.Dropout(p=dropout)
        self.dropout3 = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # 1. Masked multi-head self-attention
        norm_x = self.norm1(x)
        self_attn_out, self_attn_weights = self.self_attn(
            norm_x, norm_x, norm_x, mask=tgt_mask
        )
        x = x + self.dropout1(self_attn_out)

        # 2. Encoder-decoder cross-attention (Q = decoder, K/V = encoder)
        norm_x2 = self.norm2(x)
        cross_attn_out, cross_attn_weights = self.cross_attn(
            norm_x2, enc_output, enc_output, mask=src_mask
        )
        x = x + self.dropout2(cross_attn_out)

        # 3. Position-wise FFN
        ffn_out = self.ffn(self.norm3(x))
        x = x + self.dropout3(ffn_out)

        return x, self_attn_weights, cross_attn_weights


class TransformerDecoder(nn.Module):
    """Stack of custom Transformer Decoder layers plus linear vocabulary projection."""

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
                DecoderLayer(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output_projection = nn.Linear(d_model, vocab_size)

    def forward(
        self,
        tgt: torch.Tensor,
        enc_output: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        src_mask: Optional[torch.Tensor] = None,
        return_attentions: bool = False,
        return_intermediates: bool = False,
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], Optional[Dict[str, Any]]]:
        tok_emb = self.embedding(tgt)
        pos_enc = self.positional_encoding.get_encoding_slice(tgt.size(1))
        x = self.positional_encoding(tok_emb)

        self_attns: List[torch.Tensor] = []
        cross_attns: List[torch.Tensor] = []
        layer_outputs: List[torch.Tensor] = []

        for layer in self.layers:
            x, self_w, cross_w = layer(
                x, enc_output=enc_output, tgt_mask=tgt_mask, src_mask=src_mask
            )
            if return_attentions:
                self_attns.append(self_w)
                cross_attns.append(cross_w)
            if return_intermediates:
                layer_outputs.append(x)

        x = self.final_norm(x)
        logits = self.output_projection(x)

        intermediates: Optional[Dict[str, Any]] = None
        if return_intermediates:
            intermediates = {
                "token_embeddings": tok_emb,
                "positional_encoding": pos_enc,
                "layer_outputs": layer_outputs,
                "decoder_output": x,
            }

        return logits, self_attns, cross_attns, intermediates
