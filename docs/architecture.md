# TranslitAI Architecture

## Overview

TranslitAI uses a shared multilingual Encoder–Decoder Transformer implemented from scratch in PyTorch (`transformer/`). It maps Romanized character sequences prefixed with a target-language conditioning token (`<lang:code>`) into Unicode NFC-normalized native script characters across Indian languages.

## Model Components

1. **Multilingual Character Tokenizer (`transformer/tokenizer.py`)**
   - Special tokens: `<pad>` (`0`), `<sos>` (`1`), `<eos>` (`2`), `<unk>` (`3`).
   - Target-language conditioning tokens: `<lang:ta>`, `<lang:hi>`, `<lang:te>`, etc.
   - Source sequence: `[<lang:code>, c_1, c_2, ..., c_m, <eos>]`.
   - Decoder input: `[<lang:code>, y_1, ..., y_{n-1}]` predicting `[y_1, ..., y_n, <eos>]`.

2. **Embeddings & Sinusoidal Positional Encoding (`transformer/embeddings.py`, `transformer/positional_encoding.py`)**
   - Shared `TokenEmbedding` scaled by `sqrt(d_model)`.
   - Fixed sinusoidal positional encodings added prior to Encoder and Decoder stacks.

3. **Scaled Dot-Product & Multi-Head Attention (`transformer/attention.py`)**
   - Implements:
     $$\text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$
   - Explicit `W_q`, `W_k`, `W_v`, `W_o` linear projections split across `num_heads`.
   - Returns `[batch, num_heads, q_len, k_len]` attention maps for every layer.

4. **Custom Encoder (`transformer/encoder.py`)**
   - Pre-LN Multi-Head Self-Attention with source padding mask + residual + dropout.
   - Pre-LN Position-wise GELU Feed-Forward Network + residual + dropout + final LayerNorm.

5. **Custom Decoder (`transformer/decoder.py`)**
   - Pre-LN Masked Multi-Head Self-Attention (combined causal + padding mask).
   - Pre-LN Encoder–Decoder Cross-Attention (`Q` from decoder, `K`/`V` from encoder output).
   - Pre-LN Position-wise FFN + final LayerNorm + Linear vocabulary output projection.

6. **Inference & Decoding (`transformer/model.py`)**
   - Teacher forcing during training.
   - Autoregressive **Greedy Decoding** and length-normalized **Beam Search** with `<eos>` stopping and `max_seq_len=64`.
   - `inspect_inference()` captures real embeddings, positional encodings, causal masks, encoder self-attentions, decoder masked self-attentions, cross-attentions, and per-step candidate probabilities.
