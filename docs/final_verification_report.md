# TranslitAI Final Verification Report

## Acceptance Criteria Checklist

| # | Criterion | Status | Evidence |
|---|-----------|--------|----------|
| 1 | React frontend builds and runs | **PASS** | `npm run build` (`tsc -b && vite build`) succeeded; Vite Light Mode UI live on `http://127.0.0.1:5173/` |
| 2 | FastAPI backend runs | **PASS** | `uvicorn backend.app.main:app` started cleanly with `MODEL READY` |
| 3 | Dataset pipeline works | **PASS** | Downloaded & extracted all `21` `ai4bharat/Aksharantar` archives into `datasets/raw/` and preprocessed `41,426` train / `6,158` val / `6,300` test pairs |
| 4 | Custom Encoder works | **PASS** | `transformer/encoder.py` verified via `pytest` (`test_encoder_decoder_and_gradient_flow`) |
| 5 | Custom Decoder works | **PASS** | `transformer/decoder.py` verified via `pytest` (masked self-attention + cross-attention + teacher forcing) |
| 6 | Cross-attention works | **PASS** | Real `[1, 4, tgt_len, src_len]` cross-attention weights extracted & returned by `/api/attention` |
| 7 | Local training executes | **PASS** | Executed locally on CPU for `14` epochs (`train_loss` `3.8935 -> 0.2340`, `val_loss` `1.7822 -> 0.3816`) |
| 8 | Actual trained weights saved | **PASS** | `models/exports/multilingual_transformer.pt` (`1,572,554` parameters) |
| 9 | Checkpoint reloads | **PASS** | `export_model.py` and `ModelService.load()` reload checkpoint with `weights_only=True` |
| 10 | Generates real transliterations | **PASS** | Verified real outputs (`ta: vanakkam → வணக்கம்`, `hi: namaste → नमस्ते`, `ml: namaskaram → നമസ്കാരം`) |
| 11 | Target-language selection works | **PASS** | Distinct `<lang:code>` conditioning verified in tokenizer, model, backend, and frontend |
| 12 | Unicode output works | **PASS** | NFC-normalized native script verified across all `21` languages |
| 13 | Evaluation metrics measured | **PASS** | Held-out test CER (`0.1658`), exact-match accuracy (`36.29%`), validation/test loss, and latency saved to `models/exports/evaluation.json` |
| 14 | Attention visualization uses real values | **PASS** | `/api/attention` runs `model.inspect_inference()` and returns real tensor matrices and step probabilities |
| 15 | All operational languages pass inference | **PASS** | `21 / 21` languages verified via `pytest tests -v` |
| 16 | Documentation complete | **PASS** | `README.md` + `docs/` suite updated with verified metrics |

## Known Limitations

- **CPU Training Scale**: Because no CUDA GPU is available on this host, training used `2,000` pairs/language (`1,426` for Dogri) and `14` epochs. Full-corpus GPU training (`50k+` pairs/language, `30+` epochs) is recommended for production-grade accuracy on Perso-Arabic and rare words.
