# TranslitAI API Documentation

Base URL (local): `http://127.0.0.1:8000`

## Endpoints

### `GET /api/health`
Returns backend status, `model_status` (`MODEL READY` or `MODEL NOT TRAINED / INTEGRATED`), compute device, operational languages, and any missing artifacts.

### `GET /api/languages`
Returns all registered languages with dataset availability, raw/processed counts, training status, operational flag, and evaluation summary.

### `GET /api/model-info`
Returns loaded model architecture dimensions, parameter count, vocabulary size, training configuration, and artifact manifest.

### `GET /api/evaluation`
Returns training/validation loss history and held-out test metrics (CER, exact-match/word accuracy, test loss, average latency, and sample predictions) per language.

### `POST /api/transliterate`
Request body:
```json
{
  "text": "vanakkam",
  "target_language": "ta",
  "decoding": "beam_search",
  "beam_width": 4,
  "save_history": true
}
```
Response:
```json
{
  "input": "vanakkam",
  "target_language": "ta",
  "target_language_name": "Tamil",
  "native_script": "Tamil",
  "output": "...",
  "inference_time_ms": 14.2,
  "model_version": "1.0.0",
  "decoding": "beam_search",
  "beam_width": 4
}
```

### `POST /api/transliterate/batch`
Batch transliterates up to 32 items in one request.

### `POST /api/attention` & `GET /api/attention`
Runs model inspection (`inspect_inference`) and returns real:
- `encoder_attentions` (`[layer][head][src_len][src_len]`)
- `decoder_self_attentions` (`[layer][head][tgt_len][tgt_len]`)
- `decoder_cross_attentions` (`[layer][head][tgt_len][src_len]`)
- `encoder_embedding_norms`, `encoder_output_norms`, `positional_encoding_preview`
- `step_trace` and `beam_candidates`

### `GET /api/history`, `POST /api/history`, `DELETE /api/history`
Reads, inserts, or clears SQLite-persisted transliteration history.

### `GET /api/settings`, `PUT /api/settings`
Reads or updates default language, decoding strategy, and beam width in SQLite.
