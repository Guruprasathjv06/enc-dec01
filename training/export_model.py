"""Export trained multilingual Transformer artifacts and validate reload + inference."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import torch

from transformer.model import MultilingualTransliterationTransformer, TransformerConfig
from transformer.tokenizer import CharTokenizer
from training.config import LANGUAGE_REGISTRY


def export_model_artifacts(
    model: MultilingualTransliterationTransformer,
    tokenizer: CharTokenizer,
    training_config: Dict[str, Any],
    training_history: List[Dict[str, Any]],
    evaluation_report: Dict[str, Any],
    availability_manifest: List[Dict[str, Any]],
    dataset_stats: Dict[str, Any],
    export_dir: Path = Path("models/exports"),
    version: str = "1.0.0",
) -> Dict[str, Any]:
    """Save weights, vocab, config, language registry, evaluation, and manifest, then verify."""
    export_dir.mkdir(parents=True, exist_ok=True)

    weights_path = export_dir / "multilingual_transformer.pt"
    vocab_path = export_dir / "vocab.json"
    config_path = export_dir / "model_config.json"
    languages_path = export_dir / "languages.json"
    evaluation_path = export_dir / "evaluation.json"
    manifest_path = export_dir / "model_manifest.json"

    # 1. Save weights
    torch.save(model.state_dict(), weights_path)

    # 2. Save exact training vocabulary
    tokenizer.save(vocab_path)

    # 3. Save architecture & training configuration
    model_cfg = {
        "architecture": "MultilingualTransliterationTransformer",
        "version": version,
        "transformer": model.config.to_dict(),
        "training": training_config,
        "parameter_count": model.parameter_count(),
        "trainable_parameter_count": model.trainable_parameter_count(),
    }
    config_path.write_text(json.dumps(model_cfg, indent=2), encoding="utf-8")

    # 4. Save evaluation + training history
    eval_payload = {
        "version": version,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "training_history": training_history,
        "evaluation": evaluation_report,
    }
    evaluation_path.write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 5. Build initial language status registry before verification
    avail_by_code = {item["code"]: item for item in availability_manifest}
    trained_langs = set(evaluation_report.get("per_language", {}).keys())
    lang_entries: List[Dict[str, Any]] = []
    for spec in LANGUAGE_REGISTRY:
        avail = avail_by_code.get(spec.code, {})
        ds_stats = dataset_stats.get("languages", {}).get(spec.code, {})
        ev_stats = evaluation_report.get("per_language", {}).get(spec.code)
        is_trained = spec.code in trained_langs
        status = "Trained" if is_trained else avail.get("status", "Dataset unavailable")
        lang_entries.append(
            {
                "code": spec.code,
                "name": spec.name,
                "native_name": spec.native_name,
                "script": spec.script,
                "aksharantar_key": spec.aksharantar_key,
                "sample_roman": spec.sample_roman,
                "dataset_available": bool(avail.get("available", False)),
                "raw_counts": avail.get("raw_counts", {"train": 0, "validation": 0, "test": 0}),
                "processed_counts": {
                    "train": ds_stats.get("train", 0),
                    "validation": ds_stats.get("validation", 0),
                    "test": ds_stats.get("test", 0),
                },
                "trained": is_trained,
                "operational": False,
                "status": status,
                "evaluation": ev_stats,
            }
        )

    # 6. Reload exported checkpoint & verify compatibility + actual inference per trained language
    reloaded_tokenizer = CharTokenizer.load(vocab_path)
    reloaded_cfg_raw = json.loads(config_path.read_text(encoding="utf-8"))
    reloaded_cfg = TransformerConfig(**reloaded_cfg_raw["transformer"])
    if reloaded_tokenizer.vocab_size != reloaded_cfg.vocab_size:
        raise RuntimeError(
            f"Vocab size mismatch: tokenizer={reloaded_tokenizer.vocab_size}, config={reloaded_cfg.vocab_size}"
        )

    reloaded_model = MultilingualTransliterationTransformer(reloaded_cfg)
    reloaded_model.load_state_dict(
        torch.load(weights_path, map_location="cpu", weights_only=True)
    )
    reloaded_model.eval()

    verified_samples: Dict[str, str] = {}
    for entry in lang_entries:
        if not entry["trained"]:
            continue
        code = entry["code"]
        src_ids = reloaded_tokenizer.encode_source(
            entry["sample_roman"], code, max_len=reloaded_cfg.max_seq_len
        )
        src_tensor = torch.tensor([src_ids], dtype=torch.long)
        out_ids, _ = reloaded_model.greedy_decode(
            src_tensor,
            start_token_id=reloaded_tokenizer.get_lang_token_id(code),
            eos_token_id=reloaded_tokenizer.eos_id,
            max_len=reloaded_cfg.max_seq_len,
        )
        decoded = reloaded_tokenizer.decode(out_ids[0].tolist(), skip_special=True)
        entry["sample_output"] = decoded
        if decoded:
            entry["operational"] = True
            entry["status"] = "Operational"
            verified_samples[code] = decoded
        else:
            entry["operational"] = False
            entry["status"] = "Integration verified (empty decode)"

    languages_path.write_text(
        json.dumps(lang_entries, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    manifest = {
        "model_name": "TranslitAI Multilingual Encoder-Decoder Transformer",
        "version": version,
        "status": "MODEL READY" if verified_samples else "MODEL NOT TRAINED / INTEGRATED",
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "artifacts": {
            "weights": weights_path.name,
            "vocab": vocab_path.name,
            "config": config_path.name,
            "languages": languages_path.name,
            "evaluation": evaluation_path.name,
        },
        "parameter_count": reloaded_model.parameter_count(),
        "vocab_size": reloaded_tokenizer.vocab_size,
        "operational_languages": sorted(verified_samples.keys()),
        "verified_samples": verified_samples,
        "training_epochs_completed": len(training_history),
        "best_val_loss": min((h["val_loss"] for h in training_history), default=None),
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[Export] Exported and verified {len(verified_samples)} operational languages -> {export_dir}"
    )
    return manifest
