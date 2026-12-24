"""Automatic discovery, download, caching, and inspection of Aksharantar datasets."""

from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from huggingface_hub import HfApi, hf_hub_download

from training.config import LANGUAGE_REGISTRY, LanguageSpec

AKSHARANTAR_REPO = "ai4bharat/Aksharantar"


def discover_aksharantar_archives() -> Set[str]:
    """Query Hugging Face Hub for available Aksharantar zip files."""
    api = HfApi()
    files = api.list_repo_files(AKSHARANTAR_REPO, repo_type="dataset")
    return {Path(f).name for f in files if f.endswith(".zip")}


def _find_split_files(extract_dir: Path) -> Dict[str, List[Path]]:
    splits: Dict[str, List[Path]] = {"train": [], "validation": [], "test": []}
    for path in sorted(extract_dir.rglob("*.json")):
        name = path.name.lower()
        if "train" in name:
            splits["train"].append(path)
        elif "valid" in name or "val" in name or "dev" in name:
            splits["validation"].append(path)
        elif "test" in name:
            splits["test"].append(path)
    return splits


def _count_jsonl_lines(paths: List[Path]) -> int:
    total = 0
    for p in paths:
        with p.open("rb") as fh:
            for _ in fh:
                total += 1
    return total


def _inspect_sample_columns(paths: List[Path]) -> List[str]:
    for p in paths:
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                return list(obj.keys())
    return []


def acquire_datasets(
    raw_root: Path = Path("datasets/raw"),
    languages: Optional[List[LanguageSpec]] = None,
    report_path: Path = Path("docs/dataset_report.md"),
    manifest_path: Path = Path("datasets/dataset_availability.json"),
) -> List[Dict[str, Any]]:
    """Discover, download (with caching), extract, and validate all compatible datasets."""
    raw_root.mkdir(parents=True, exist_ok=True)
    target_langs = languages or LANGUAGE_REGISTRY

    available_zips: Set[str] = set()
    discovery_error: Optional[str] = None
    try:
        available_zips = discover_aksharantar_archives()
    except Exception as exc:
        discovery_error = str(exc)

    records: List[Dict[str, Any]] = []

    for lang in target_langs:
        zip_name = f"{lang.aksharantar_key}.zip"
        lang_dir = raw_root / lang.code
        lang_dir.mkdir(parents=True, exist_ok=True)
        cached_zip = lang_dir / zip_name

        split_files = _find_split_files(lang_dir)
        has_extracted = bool(split_files["train"] and split_files["test"])

        if not has_extracted:
            is_available = (zip_name in available_zips) or cached_zip.exists() or (discovery_error is not None)
            if not is_available and available_zips:
                records.append(
                    {
                        "code": lang.code,
                        "name": lang.name,
                        "native_name": lang.native_name,
                        "script": lang.script,
                        "aksharantar_key": lang.aksharantar_key,
                        "source": AKSHARANTAR_REPO,
                        "status": "Dataset unavailable",
                        "available": False,
                        "raw_counts": {"train": 0, "validation": 0, "test": 0},
                        "columns": [],
                        "error": f"{zip_name} not found in {AKSHARANTAR_REPO}",
                    }
                )
                continue

            try:
                if not cached_zip.exists():
                    print(f"[Dataset] Downloading {zip_name} for {lang.name} ({lang.code})...")
                    hf_path = hf_hub_download(
                        repo_id=AKSHARANTAR_REPO,
                        filename=zip_name,
                        repo_type="dataset",
                    )
                    shutil.copy2(hf_path, cached_zip)
                else:
                    print(f"[Dataset] Using cached zip {cached_zip}")

                print(f"[Dataset] Extracting {cached_zip} -> {lang_dir}...")
                with zipfile.ZipFile(cached_zip, "r") as zf:
                    zf.extractall(lang_dir)
                split_files = _find_split_files(lang_dir)
            except Exception as exc:
                records.append(
                    {
                        "code": lang.code,
                        "name": lang.name,
                        "native_name": lang.native_name,
                        "script": lang.script,
                        "aksharantar_key": lang.aksharantar_key,
                        "source": AKSHARANTAR_REPO,
                        "status": "Dataset unavailable",
                        "available": False,
                        "raw_counts": {"train": 0, "validation": 0, "test": 0},
                        "columns": [],
                        "error": str(exc),
                    }
                )
                continue

        all_files = split_files["train"] + split_files["validation"] + split_files["test"]
        columns = _inspect_sample_columns(all_files)
        raw_counts = {
            "train": _count_jsonl_lines(split_files["train"]),
            "validation": _count_jsonl_lines(split_files["validation"]),
            "test": _count_jsonl_lines(split_files["test"]),
        }

        has_valid_schema = "english word" in columns and "native word" in columns
        ok = has_valid_schema and raw_counts["train"] > 0 and raw_counts["test"] > 0

        records.append(
            {
                "code": lang.code,
                "name": lang.name,
                "native_name": lang.native_name,
                "script": lang.script,
                "aksharantar_key": lang.aksharantar_key,
                "source": f"https://huggingface.co/datasets/{AKSHARANTAR_REPO}",
                "license": "CC-BY-4.0 / CC (Aksharantar)",
                "status": "Dataset ready" if ok else "Dataset unavailable",
                "available": ok,
                "raw_counts": raw_counts,
                "columns": columns,
                "split_files": {
                    k: [str(p.as_posix()) for p in v] for k, v in split_files.items()
                },
            }
        )
        print(
            f"[Dataset] {lang.name} ({lang.code}): train={raw_counts['train']}, "
            f"val={raw_counts['validation']}, test={raw_counts['test']}"
        )

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_dataset_report(records, report_path)
    return records


def _write_dataset_report(records: List[Dict[str, Any]], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    ready_count = sum(1 for r in records if r["available"])
    lines = [
        "# TranslitAI Multilingual Dataset Availability & Inspection Report",
        "",
        f"- **Primary Source**: [ai4bharat/Aksharantar](https://huggingface.co/datasets/{AKSHARANTAR_REPO})",
        f"- **Reference Repository**: [AI4Bharat/IndicXlit](https://github.com/AI4Bharat/IndicXlit)",
        f"- **Languages Discovered & Ready**: `{ready_count} / {len(records)}`",
        "",
        "| Code | Language | Script | Aksharantar Key | Raw Train | Raw Validation | Raw Test | Status |",
        "|------|----------|--------|-----------------|-----------|----------------|----------|--------|",
    ]
    for r in records:
        rc = r["raw_counts"]
        lines.append(
            f"| `{r['code']}` | {r['name']} ({r['native_name']}) | {r['script']} | `{r['aksharantar_key']}` | "
            f"{rc['train']:,} | {rc['validation']:,} | {rc['test']:,} | {r['status']} |"
        )
    lines.extend(
        [
            "",
            "## Detected Schema & Integrity Notes",
            "",
            "- Source column: `english word` (Romanized input)",
            "- Target column: `native word` (Native-script output)",
            "- Languages without a dedicated `valid` file (e.g., `doi` / Dogri) derive a clean validation split from `train` during preprocessing with strict deduplication and zero train/val/test overlap.",
        ]
    )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
