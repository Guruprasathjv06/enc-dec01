# Model Integration Guide

## Exported Artifact Contract (`models/exports/`)

The FastAPI backend (`backend/app/services/model_service.py`) resolves `MODEL_EXPORT_DIR` relative to the project root (default: `models/exports`) and requires:

1. `multilingual_transformer.pt` — PyTorch `state_dict`
2. `vocab.json` — Exact `CharTokenizer` vocabulary used during training
3. `model_config.json` — `TransformerConfig` + `training` metadata
4. `languages.json` — Language registry with verified `operational` flags
5. `evaluation.json` — Held-out test evaluation metrics and training history
6. `model_manifest.json` — Version, parameter count, and verified sample outputs

## Startup & Validation Flow

1. On FastAPI startup (`lifespan`), `ModelService.load()` verifies all 6 files exist.
2. It validates `tokenizer.vocab_size == TransformerConfig.vocab_size`.
3. It instantiates `MultilingualTransliterationTransformer` and loads `state_dict` with `weights_only=True`.
4. If any artifact is missing or incompatible, the server stays online in `MODEL NOT TRAINED / INTEGRATED` state, returning HTTP `503` on `/api/transliterate` and `/api/attention` instead of fabricating predictions.
