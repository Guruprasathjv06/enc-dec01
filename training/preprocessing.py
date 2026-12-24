"""Multilingual preprocessing, deduplication, leakage prevention, and vocabulary builder."""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from transformer.tokenizer import CharTokenizer
from training.config import LANGUAGE_BY_CODE, LanguageSpec

ROMAN_VALID_RE = re.compile(r"^[a-z0-9\s\-']+$")


def _contains_target_script(text: str, spec: Optional[LanguageSpec]) -> bool:
    if not text:
        return False
    if spec is None:
        return any(ord(ch) > 127 for ch in text)
    lo, hi = spec.unicode_range
    # Also allow extended Perso-Arabic range for Urdu/Sindhi/Kashmiri
    extra_arabic = (0x0600, 0x077F) if lo == 0x0600 else None
    for ch in text:
        cp = ord(ch)
        if lo <= cp <= hi:
            return True
        if extra_arabic and extra_arabic[0] <= cp <= extra_arabic[1]:
            return True
    return False


def _stream_reservoir_sample(
    file_paths: List[Path],
    lang_code: str,
    max_samples: int,
    seed: int,
    max_seq_len: int,
    forbidden_pairs: Optional[Set[Tuple[str, str]]] = None,
    max_scan_multiplier: int = 8,
) -> List[Dict[str, str]]:
    """Stream JSONL files with bounded RAM & bounded scan via reservoir sampling."""
    rng = random.Random(seed)
    spec = LANGUAGE_BY_CODE.get(lang_code)
    reservoir: List[Dict[str, str]] = []
    seen_local: Set[Tuple[str, str]] = set()
    accepted_count = 0
    max_candidates = max(max_samples * max_scan_multiplier, max_samples)

    for path in file_paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if accepted_count >= max_candidates:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue

                raw_src = str(row.get("english word", "") or "")
                raw_tgt = str(row.get("native word", "") or "")

                src = CharTokenizer.normalize_roman(raw_src)
                tgt = CharTokenizer.normalize_native(raw_tgt)

                if not src or not tgt:
                    continue
                if len(src) > max_seq_len - 2 or len(tgt) > max_seq_len - 2:
                    continue
                if not ROMAN_VALID_RE.match(src):
                    continue
                if not _contains_target_script(tgt, spec):
                    continue

                pair = (src, tgt)
                if pair in seen_local:
                    continue
                if forbidden_pairs and pair in forbidden_pairs:
                    continue
                seen_local.add(pair)

                item = {"source": src, "target": tgt, "language": lang_code}
                accepted_count += 1
                if len(reservoir) < max_samples:
                    reservoir.append(item)
                else:
                    j = rng.randint(0, accepted_count - 1)
                    if j < max_samples:
                        reservoir[j] = item
        if accepted_count >= max_candidates:
            break

    return reservoir


def preprocess_multilingual_datasets(
    availability_manifest: List[Dict[str, Any]],
    processed_root: Path = Path("datasets/processed"),
    max_train_per_lang: int = 5000,
    max_val_per_lang: int = 600,
    max_test_per_lang: int = 600,
    max_seq_len: int = 64,
    seed: int = 42,
) -> Dict[str, Any]:
    """Preprocess, deduplicate, prevent train/val/test leakage, and build shared vocabulary."""
    for split in ("train", "validation", "test"):
        (processed_root / split).mkdir(parents=True, exist_ok=True)

    stats: Dict[str, Any] = {
        "languages": {},
        "total_train": 0,
        "total_validation": 0,
        "total_test": 0,
        "num_languages": 0,
        "vocab_size": 0,
        "avg_source_len": 0.0,
        "avg_target_len": 0.0,
        "max_source_len": 0,
        "max_target_len": 0,
    }

    all_src: List[str] = []
    all_tgt: List[str] = []
    active_langs: List[str] = []
    src_len_sum = 0
    tgt_len_sum = 0
    total_pairs_for_len = 0

    for entry in availability_manifest:
        if not entry.get("available"):
            continue
        code = entry["code"]
        split_files = entry["split_files"]
        train_files = [Path(p) for p in split_files.get("train", [])]
        val_files = [Path(p) for p in split_files.get("validation", [])]
        test_files = [Path(p) for p in split_files.get("test", [])]

        # 1. Sample held-out test first
        test_rows = _stream_reservoir_sample(
            test_files,
            lang_code=code,
            max_samples=max_test_per_lang,
            seed=seed + 1,
            max_seq_len=max_seq_len,
        )
        forbidden = {(r["source"], r["target"]) for r in test_rows}

        # 2. Sample validation excluding test pairs (or carve 10% from train if no valid file)
        if val_files:
            val_rows = _stream_reservoir_sample(
                val_files,
                lang_code=code,
                max_samples=max_val_per_lang,
                seed=seed + 2,
                max_seq_len=max_seq_len,
                forbidden_pairs=forbidden,
            )
            forbidden.update((r["source"], r["target"]) for r in val_rows)
            train_rows = _stream_reservoir_sample(
                train_files,
                lang_code=code,
                max_samples=max_train_per_lang,
                seed=seed,
                max_seq_len=max_seq_len,
                forbidden_pairs=forbidden,
            )
        else:
            combined_train = _stream_reservoir_sample(
                train_files,
                lang_code=code,
                max_samples=max_train_per_lang + max_val_per_lang,
                seed=seed,
                max_seq_len=max_seq_len,
                forbidden_pairs=forbidden,
            )
            rng = random.Random(seed)
            rng.shuffle(combined_train)
            val_cut = min(max_val_per_lang, max(1, int(0.1 * len(combined_train))))
            val_rows = combined_train[:val_cut]
            train_rows = combined_train[val_cut : val_cut + max_train_per_lang]

        if not train_rows or not val_rows or not test_rows:
            continue

        # Write processed JSONL per language and split
        for split_name, rows in (
            ("train", train_rows),
            ("validation", val_rows),
            ("test", test_rows),
        ):
            out_file = processed_root / split_name / f"{code}.jsonl"
            with out_file.open("w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

        active_langs.append(code)
        for row in train_rows:
            all_src.append(row["source"])
            all_tgt.append(row["target"])
            src_len_sum += len(row["source"])
            tgt_len_sum += len(row["target"])
            stats["max_source_len"] = max(stats["max_source_len"], len(row["source"]) + 2)
            stats["max_target_len"] = max(stats["max_target_len"], len(row["target"]) + 2)
            total_pairs_for_len += 1

        # Also include val/test characters? No! Vocab must be built strictly from training data
        # (plus all registered language tokens) to avoid data leakage.
        stats["languages"][code] = {
            "name": entry["name"],
            "native_name": entry["native_name"],
            "script": entry["script"],
            "train": len(train_rows),
            "validation": len(val_rows),
            "test": len(test_rows),
        }
        stats["total_train"] += len(train_rows)
        stats["total_validation"] += len(val_rows)
        stats["total_test"] += len(test_rows)

    tokenizer = CharTokenizer()
    tokenizer.fit(all_src, all_tgt, active_langs, min_freq=1)
    vocab_path = processed_root / "vocab.json"
    tokenizer.save(vocab_path)

    stats["num_languages"] = len(active_langs)
    stats["active_languages"] = active_langs
    stats["vocab_size"] = tokenizer.vocab_size
    stats["avg_source_len"] = round(src_len_sum / max(1, total_pairs_for_len), 2)
    stats["avg_target_len"] = round(tgt_len_sum / max(1, total_pairs_for_len), 2)

    (processed_root / "stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return stats
