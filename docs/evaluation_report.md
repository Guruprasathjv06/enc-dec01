# TranslitAI Evaluation Report

All metrics below are measured directly on held-out `datasets/processed/test/` splits using the exported `models/exports/multilingual_transformer.pt` checkpoint (`1,572,554` parameters, `vocab_size=714`, `14` epochs on CPU with unit-variance embedding initialization, bucketed batching, and `OneCycleLR`).

## Overall Summary (`greedy` decoding, 100 test pairs/language = 2,100 samples)

- **Languages Evaluated**: `21`
- **Overall Validation Loss**: `0.3907`
- **Overall Test Loss**: `0.4915`
- **Overall Character Error Rate (CER)**: `0.1658` (`16.58%`)
- **Overall Exact-Match / Word Accuracy**: `0.3629` (`36.29%`)
- **Average Inference Latency**: `53.61 ms` / word on CPU

## Per-Language Held-Out Test Metrics

| Code | Language | Val Loss | Test Loss | CER | Exact-Match Acc | Avg Latency (ms) |
|------|----------|----------|-----------|-----|-----------------|------------------|
| `ta` | Tamil | 0.1924 | 0.2604 | 0.0971 | 46.0% | 60.01 |
| `hi` | Hindi | 0.5226 | 0.5090 | 0.1697 | 32.0% | 59.03 |
| `te` | Telugu | 0.2720 | 0.2702 | 0.1335 | 44.0% | 75.36 |
| `ml` | Malayalam | 0.2692 | 0.3611 | 0.1719 | 29.0% | 72.71 |
| `kn` | Kannada | 0.2832 | 0.2896 | 0.0816 | 45.0% | 64.06 |
| `bn` | Bengali | 0.4598 | 0.5564 | 0.2479 | 20.0% | 62.01 |
| `gu` | Gujarati | 0.4209 | 0.5318 | 0.1981 | 27.0% | 57.42 |
| `mr` | Marathi | 0.3446 | 0.4435 | 0.1595 | 36.0% | 51.30 |
| `pa` | Punjabi | 0.5983 | 0.9405 | 0.2493 | 21.0% | 48.74 |
| `or` | Odia | 0.5443 | 0.4914 | 0.2143 | 21.0% | 53.93 |
| `as` | Assamese | 0.3872 | 0.3858 | 0.1618 | 42.0% | 59.19 |
| `ur` | Urdu | 0.4151 | 1.2140 | 0.3111 | 10.0% | 42.40 |
| `sa` | Sanskrit | 0.1758 | 0.1827 | 0.0645 | 62.0% | 53.54 |
| `ne` | Nepali | 0.2909 | 0.3811 | 0.1548 | 33.0% | 52.92 |
| `kok` | Konkani | 0.2908 | 0.3376 | 0.1323 | 37.0% | 59.57 |
| `mai` | Maithili | 0.3303 | 0.3431 | 0.1511 | 38.0% | 40.50 |
| `sd` | Sindhi | 0.3590 | 0.6336 | 0.2359 | 33.0% | 29.94 |
| `mni` | Manipuri | 0.1487 | 0.1871 | 0.0598 | 78.0% | 42.99 |
| `brx` | Bodo | 0.2385 | 0.2538 | 0.0873 | 62.0% | 64.58 |
| `kas` | Kashmiri | 0.9408 | 0.8902 | 0.3268 | 18.0% | 38.13 |
| `doi` | Dogri | 0.7211 | 0.8577 | 0.2721 | 28.0% | 37.57 |

## Training Loss Progression & Limitations

- Training loss decreased monotonically from `3.8935` (Epoch 1) to `0.2340` (Epoch 14); validation loss decreased monotonically from `1.7822` to `0.3816`.
- **Honest CPU-Budget Limitations**: Training was capped at `2,000` training pairs per language (`1,426` for Dogri) and `14` epochs (~26 minutes on CPU). Languages with Perso-Arabic vowel omission (`ur`, `kas`, `sd`) or smaller/noisier splits benefit further from larger GPU runs (`50k+` pairs/language).
