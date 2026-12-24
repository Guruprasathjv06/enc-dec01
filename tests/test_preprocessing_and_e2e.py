"""Preprocessing, data leakage prevention, and end-to-end inference tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from training.preprocessing import preprocess_multilingual_datasets


def test_preprocessing_dedup_and_no_leakage(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)

    train_file = raw_dir / "ta_train.json"
    val_file = raw_dir / "ta_valid.json"
    test_file = raw_dir / "ta_test.json"

    train_rows = [
        {"english word": "vanakkam", "native word": "வணக்கம்"},
        {"english word": "vanakkam", "native word": "வணக்கம்"},  # duplicate
        {"english word": "nanri", "native word": "நன்றி"},
        {"english word": "testleak", "native word": "தமிழ்"},  # overlaps with test
        {"english word": "invalid123$$$", "native word": "தமிழ்"},  # invalid chars
    ]
    val_rows = [{"english word": "kaalai", "native word": "காலை"}]
    test_rows = [{"english word": "testleak", "native word": "தமிழ்"}]

    train_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows), encoding="utf-8"
    )
    val_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows), encoding="utf-8"
    )
    test_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in test_rows), encoding="utf-8"
    )

    manifest = [
        {
            "code": "ta",
            "name": "Tamil",
            "native_name": "தமிழ்",
            "script": "Tamil",
            "available": True,
            "split_files": {
                "train": [str(train_file)],
                "validation": [str(val_file)],
                "test": [str(test_file)],
            },
        }
    ]
    processed = tmp_path / "processed"
    stats = preprocess_multilingual_datasets(
        availability_manifest=manifest,
        processed_root=processed,
        max_train_per_lang=100,
        max_val_per_lang=50,
        max_test_per_lang=50,
        max_seq_len=64,
    )

    assert stats["num_languages"] == 1
    assert stats["languages"]["ta"]["train"] == 2  # vanakkam (deduped) + nanri
    assert stats["languages"]["ta"]["validation"] == 1
    assert stats["languages"]["ta"]["test"] == 1

    train_loaded = [
        json.loads(line)["source"]
        for line in (processed / "train" / "ta.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert "testleak" not in train_loaded
    assert "invalid123$$$" not in train_loaded


def test_exported_model_e2e_inference_across_operational_languages() -> None:
    manifest_path = Path("models/exports/model_manifest.json")
    if not manifest_path.exists():
        pytest.skip("Exported model artifacts not yet generated.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "MODEL READY":
        pytest.skip("Model not yet in MODEL READY state.")

    from backend.app.main import app

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["model_status"] == "MODEL READY"
        op_langs = health["operational_languages"]
        assert len(op_langs) >= 1

        # Verify model-info and evaluation endpoints
        model_info = client.get("/api/model-info").json()
        assert model_info["parameter_count"] > 0
        eval_res = client.get("/api/evaluation").json()
        assert eval_res["available"] is True

        # Test real inference for every operational language
        langs_res = client.get("/api/languages").json()["languages"]
        by_code = {l["code"]: l for l in langs_res}
        for code in op_langs:
            sample = by_code[code]["sample_roman"]
            res = client.post(
                "/api/transliterate",
                json={
                    "text": sample,
                    "target_language": code,
                    "decoding": "greedy",
                    "save_history": False,
                },
            )
            assert res.status_code == 200
            body = res.json()
            assert body["output"]
            assert any(ord(ch) > 127 for ch in body["output"])

        # Test beam search + attention extraction for Transformer Lab
        first_lang = op_langs[0]
        sample = by_code[first_lang]["sample_roman"]
        beam_res = client.post(
            "/api/transliterate",
            json={
                "text": sample,
                "target_language": first_lang,
                "decoding": "beam_search",
                "beam_width": 3,
                "save_history": False,
            },
        )
        assert beam_res.status_code == 200

        attn_res = client.post(
            "/api/attention",
            json={
                "text": sample,
                "target_language": first_lang,
                "decoding": "greedy",
            },
        )
        assert attn_res.status_code == 200
        attn_body = attn_res.json()
        assert len(attn_body["encoder_attentions"]) == model_info["transformer_config"]["num_encoder_layers"]
        assert len(attn_body["decoder_cross_attentions"]) == model_info["transformer_config"]["num_decoder_layers"]
        assert len(attn_body["step_trace"]) >= 1
