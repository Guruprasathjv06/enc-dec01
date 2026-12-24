# TranslitAI Multilingual Dataset Availability & Inspection Report

- **Primary Source**: [ai4bharat/Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar)
- **Reference Repository**: [AI4Bharat/IndicXlit](https://github.com/AI4Bharat/IndicXlit)
- **Languages Discovered & Ready**: `21 / 21`

| Code | Language | Script | Aksharantar Key | Raw Train | Raw Validation | Raw Test | Status |
|------|----------|--------|-----------------|-----------|----------------|----------|--------|
| `ta` | Tamil (தமிழ்) | Tamil | `tam` | 3,230,902 | 8,824 | 11,499 | Dataset ready |
| `hi` | Hindi (हिन्दी) | Devanagari | `hin` | 1,299,155 | 6,357 | 10,112 | Dataset ready |
| `te` | Telugu (తెలుగు) | Telugu | `tel` | 2,429,562 | 7,681 | 10,260 | Dataset ready |
| `ml` | Malayalam (മലയാളം) | Malayalam | `mal` | 4,100,621 | 7,613 | 12,451 | Dataset ready |
| `kn` | Kannada (ಕನ್ನಡ) | Kannada | `kan` | 2,906,728 | 7,025 | 11,380 | Dataset ready |
| `bn` | Bengali (বাংলা) | Bengali | `ben` | 1,231,428 | 11,276 | 14,167 | Dataset ready |
| `gu` | Gujarati (ગુજરાતી) | Gujarati | `guj` | 1,143,212 | 12,419 | 18,077 | Dataset ready |
| `mr` | Marathi (मराठी) | Devanagari | `mar` | 1,452,748 | 7,646 | 12,190 | Dataset ready |
| `pa` | Punjabi (ਪੰਜਾਬੀ) | Gurmukhi | `pan` | 514,724 | 8,880 | 11,237 | Dataset ready |
| `or` | Odia (ଓଡ଼ିଆ) | Odia | `ori` | 346,492 | 3,093 | 4,228 | Dataset ready |
| `as` | Assamese (অসমীয়া) | Bengali-Assamese | `asm` | 178,630 | 3,788 | 5,506 | Dataset ready |
| `ur` | Urdu (اردو) | Perso-Arabic | `urd` | 699,024 | 12,419 | 14,878 | Dataset ready |
| `sa` | Sanskrit (संस्कृतम्) | Devanagari | `san` | 1,813,369 | 3,398 | 5,302 | Dataset ready |
| `ne` | Nepali (नेपाली) | Devanagari | `nep` | 2,397,414 | 2,804 | 4,101 | Dataset ready |
| `kok` | Konkani (कोंकणी) | Devanagari | `kok` | 612,525 | 3,502 | 5,042 | Dataset ready |
| `mai` | Maithili (मैथिली) | Devanagari | `mai` | 282,639 | 3,790 | 5,449 | Dataset ready |
| `sd` | Sindhi (سنڌي) | Perso-Arabic | `sid` | 59,715 | 8,375 | 6,407 | Dataset ready |
| `mni` | Manipuri (ꯃꯩꯇꯩꯂꯣꯟ) | Meetei Mayek | `mni` | 10,060 | 3,260 | 4,889 | Dataset ready |
| `brx` | Bodo (बड़ो) | Devanagari | `brx` | 35,618 | 3,068 | 4,081 | Dataset ready |
| `kas` | Kashmiri (كٲشُر) | Perso-Arabic | `kas` | 46,635 | 4,456 | 6,908 | Dataset ready |
| `doi` | Dogri (डोगरी) | Devanagari | `doi` | 1,584 | 0 | 2,000 | Dataset ready |

## Detected Schema & Integrity Notes

- Source column: `english word` (Romanized input)
- Target column: `native word` (Native-script output)
- Languages without a dedicated `valid` file (e.g., `doi` / Dogri) derive a clean validation split from `train` during preprocessing with strict deduplication and zero train/val/test overlap.
