"""Automated tests for custom Transformer, preprocessing, training loop, and API."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from transformer.attention import MultiHeadAttention, ScaledDotProductAttention
from transformer.decoder import TransformerDecoder
from transformer.encoder import TransformerEncoder
from transformer.masks import (
    create_causal_mask,
    create_src_padding_mask,
    create_tgt_mask,
)
from transformer.model import MultilingualTransliterationTransformer, TransformerConfig
from transformer.tokenizer import CharTokenizer
from training.checkpoint_manager import CheckpointManager


def _build_sample_tokenizer() -> CharTokenizer:
    tok = CharTokenizer()
    tok.fit(
        ["vanakkam", "namaste", "namaskaram"],
        ["வணக்கம்", "नमस्ते", "నమస్కారం"],
        ["ta", "hi", "te"],
    )
    return tok


def test_tokenizer_and_vocabulary_consistency() -> None:
    tok = _build_sample_tokenizer()
    assert tok.pad_id == 0
    assert tok.sos_id == 1
    assert tok.eos_id == 2
    assert tok.unk_id == 3

    src_ids = tok.encode_source("Vanakkam", "ta", max_len=32)
    assert src_ids[0] == tok.get_lang_token_id("ta")
    assert src_ids[-1] == tok.eos_id

    tgt_ids = tok.encode_target("வணக்கம்", "ta", max_len=32)
    decoded = tok.decode(tgt_ids, skip_special=True)
    assert decoded == unicodedata.normalize("NFC", "வணக்கம்")

    # Round-trip save/load
    tmp_path = Path("tests/_tmp_vocab.json")
    try:
        tok.save(tmp_path)
        loaded = CharTokenizer.load(tmp_path)
        assert loaded.token_to_id == tok.token_to_id
        assert loaded.language_tokens == tok.language_tokens
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def test_masks_padding_and_causal() -> None:
    src = torch.tensor([[4, 5, 6, 0, 0]])
    src_mask = create_src_padding_mask(src, pad_idx=0)
    assert src_mask.shape == (1, 1, 1, 5)
    assert src_mask[0, 0, 0].tolist() == [True, True, True, False, False]

    causal = create_causal_mask(4)
    assert causal.shape == (1, 1, 4, 4)
    assert causal[0, 0, 0].tolist() == [True, False, False, False]
    assert causal[0, 0, 2].tolist() == [True, True, True, False]

    tgt = torch.tensor([[4, 5, 0, 0]])
    tgt_mask = create_tgt_mask(tgt, pad_idx=0)
    assert tgt_mask.shape == (1, 1, 4, 4)
    assert not bool(tgt_mask[0, 0, 3, 2])


def test_scaled_dot_product_and_multihead_attention() -> None:
    sdpa = ScaledDotProductAttention(dropout=0.0)
    q = torch.randn(2, 4, 5, 16)
    k = torch.randn(2, 4, 7, 16)
    v = torch.randn(2, 4, 7, 16)
    ctx, weights = sdpa(q, k, v)
    assert ctx.shape == (2, 4, 5, 16)
    assert weights.shape == (2, 4, 5, 7)
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    mha = MultiHeadAttention(d_model=64, num_heads=4, dropout=0.0)
    x = torch.randn(2, 5, 64)
    y = torch.randn(2, 7, 64)
    out, attn = mha(x, y, y)
    assert out.shape == (2, 5, 64)
    assert attn.shape == (2, 4, 5, 7)


def test_encoder_decoder_and_gradient_flow() -> None:
    tok = _build_sample_tokenizer()
    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=128,
        dropout=0.0,
        max_seq_len=32,
        pad_idx=tok.pad_id,
    )
    model = MultilingualTransliterationTransformer(cfg)
    src = torch.tensor([tok.encode_source("vanakkam", "ta", 32)])
    tgt = torch.tensor([tok.encode_target("வணக்கம்", "ta", 32)])
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]

    out = model(src, tgt_in, return_attentions=True, return_intermediates=True)
    logits = out["logits"]
    assert logits.shape == (1, tgt_in.size(1), tok.vocab_size)
    assert len(out["encoder_attentions"]) == 2
    assert len(out["decoder_self_attentions"]) == 2
    assert len(out["decoder_cross_attentions"]) == 2
    assert out["decoder_cross_attentions"][0].shape == (1, 4, tgt_in.size(1), src.size(1))

    loss = torch.nn.CrossEntropyLoss(ignore_index=tok.pad_id)(
        logits.reshape(-1, tok.vocab_size), tgt_out.reshape(-1)
    )
    loss.backward()

    grad_norms = [
        p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert sum(grad_norms) > 0.0


def test_decoding_language_conditioning_and_checkpoints(tmp_path: Path) -> None:
    tok = _build_sample_tokenizer()
    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        d_model=64,
        num_heads=4,
        num_encoder_layers=2,
        num_decoder_layers=2,
        d_ff=128,
        dropout=0.0,
        max_seq_len=24,
        pad_idx=tok.pad_id,
    )
    model = MultilingualTransliterationTransformer(cfg)
    src_ta = torch.tensor([tok.encode_source("vanakkam", "ta", 24)])
    greedy_ids, trace = model.greedy_decode(
        src_ta, start_token_id=tok.get_lang_token_id("ta"), eos_token_id=tok.eos_id, max_len=12
    )
    assert greedy_ids.shape[0] == 1
    assert greedy_ids[0, 0].item() == tok.get_lang_token_id("ta")
    assert len(trace) >= 1

    beam_ids, candidates = model.beam_search_decode(
        src_ta,
        start_token_id=tok.get_lang_token_id("ta"),
        eos_token_id=tok.eos_id,
        beam_width=3,
        max_len=12,
    )
    assert beam_ids.shape[0] == 1
    assert len(candidates) >= 1

    # Language conditioning uses distinct start token IDs
    assert tok.get_lang_token_id("ta") != tok.get_lang_token_id("hi")

    # Checkpoint save & reload
    mgr = CheckpointManager(tmp_path / "ckpts")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    mgr.save(
        model=model,
        optimizer=opt,
        scheduler=None,
        epoch=1,
        best_val_loss=1.23,
        history=[{"epoch": 1, "train_loss": 1.5, "val_loss": 1.23}],
        model_config=cfg.to_dict(),
        training_config={"epochs": 1},
        is_best=True,
    )
    reloaded_ckpt = mgr.load_best()
    assert reloaded_ckpt is not None
    reloaded_model = MultilingualTransliterationTransformer(cfg)
    reloaded_model.load_state_dict(reloaded_ckpt["model_state_dict"])
    for p1, p2 in zip(model.parameters(), reloaded_model.parameters()):
        assert torch.allclose(p1, p2)


def test_api_graceful_untrained_and_sqlite_endpoints() -> None:
    from backend.app.main import app

    with TestClient(app) as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_status"] in ("MODEL READY", "MODEL NOT TRAINED / INTEGRATED")

        langs_res = client.get("/api/languages")
        assert langs_res.status_code == 200
        assert langs_res.json()["total_languages"] >= 20

        settings_res = client.put(
            "/api/settings",
            json={"default_language": "ta", "default_decoding": "beam_search", "default_beam_width": 4},
        )
        assert settings_res.status_code == 200
        assert settings_res.json()["default_language"] == "ta"
