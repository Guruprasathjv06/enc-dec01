"""Per-language held-out test evaluation (CER, exact-match/word accuracy, test loss, latency)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformer.model import MultilingualTransliterationTransformer
from transformer.tokenizer import CharTokenizer
from training.config import LANGUAGE_BY_CODE
from training.dataset import TransliterationDataset, collate_transliteration_batch


def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


@torch.no_grad()
def evaluate_multilingual_model(
    model: MultilingualTransliterationTransformer,
    tokenizer: CharTokenizer,
    processed_root: Path = Path("datasets/processed"),
    languages: List[str] | None = None,
    max_seq_len: int = 64,
    max_eval_samples_per_lang: int = 200,
    decoding: str = "greedy",
    beam_width: int = 4,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Evaluate every trained language independently on held-out test data."""
    model.eval()
    dev = torch.device(device)
    model.to(dev)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)

    test_dir = processed_root / "test"
    val_dir = processed_root / "validation"
    target_langs = languages or sorted(p.stem for p in test_dir.glob("*.jsonl"))

    per_language: Dict[str, Any] = {}
    total_chars = 0
    total_edits = 0
    total_exact = 0
    total_examples = 0
    total_latency_ms = 0.0
    loss_sum = 0.0
    val_loss_sum = 0.0
    lang_count = 0

    for code in target_langs:
        test_file = test_dir / f"{code}.jsonl"
        if not test_file.exists():
            continue

        # 1. Held-out test loss (all test rows for this language)
        test_ds = TransliterationDataset(
            test_dir, tokenizer=tokenizer, max_seq_len=max_seq_len, languages=[code]
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=64,
            shuffle=False,
            collate_fn=lambda b: collate_transliteration_batch(b, pad_idx=tokenizer.pad_id),
        )
        lang_test_loss = 0.0
        for batch in test_loader:
            src = batch["src"].to(dev)
            tgt_in = batch["tgt_input"].to(dev)
            tgt_out = batch["tgt_output"].to(dev)
            logits = model(src, tgt_in)["logits"]
            lang_test_loss += float(
                criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1)).item()
            )
        lang_test_loss /= max(1, len(test_loader))

        # Validation loss for this language
        lang_val_loss = lang_test_loss
        if (val_dir / f"{code}.jsonl").exists():
            val_ds = TransliterationDataset(
                val_dir, tokenizer=tokenizer, max_seq_len=max_seq_len, languages=[code]
            )
            val_loader = DataLoader(
                val_ds,
                batch_size=64,
                shuffle=False,
                collate_fn=lambda b: collate_transliteration_batch(b, pad_idx=tokenizer.pad_id),
            )
            vloss = 0.0
            for batch in val_loader:
                src = batch["src"].to(dev)
                tgt_in = batch["tgt_input"].to(dev)
                tgt_out = batch["tgt_output"].to(dev)
                logits = model(src, tgt_in)["logits"]
                vloss += float(
                    criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1)).item()
                )
            lang_val_loss = vloss / max(1, len(val_loader))

        # 2. Autoregressive decoding metrics (CER, Exact-Match / Word Accuracy, Latency)
        rows: List[Dict[str, str]] = []
        with test_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    rows.append(json.loads(line))
        eval_rows = rows[:max_eval_samples_per_lang]

        lang_edits = 0
        lang_chars = 0
        lang_exact = 0
        lang_lat_ms = 0.0
        sample_predictions: List[Dict[str, Any]] = []
        start_tok_id = tokenizer.get_lang_token_id(code)

        for idx, row in enumerate(eval_rows):
            src_ids = tokenizer.encode_source(row["source"], code, max_len=max_seq_len)
            src_tensor = torch.tensor([src_ids], dtype=torch.long, device=dev)

            t0 = time.perf_counter()
            if decoding == "beam_search":
                gen_ids, _ = model.beam_search_decode(
                    src_tensor,
                    start_token_id=start_tok_id,
                    eos_token_id=tokenizer.eos_id,
                    beam_width=beam_width,
                    max_len=max_seq_len,
                )
            else:
                gen_ids, _ = model.greedy_decode(
                    src_tensor,
                    start_token_id=start_tok_id,
                    eos_token_id=tokenizer.eos_id,
                    max_len=max_seq_len,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            lang_lat_ms += elapsed_ms

            pred = tokenizer.decode(gen_ids[0].tolist(), skip_special=True)
            ref = CharTokenizer.normalize_native(row["target"])

            dist = levenshtein_distance(pred, ref)
            lang_edits += dist
            lang_chars += max(1, len(ref))
            is_exact = pred == ref
            if is_exact:
                lang_exact += 1

            if idx < 5:
                sample_predictions.append(
                    {
                        "source": row["source"],
                        "reference": ref,
                        "prediction": pred,
                        "exact_match": is_exact,
                    }
                )

        n_eval = max(1, len(eval_rows))
        cer = round(lang_edits / max(1, lang_chars), 4)
        exact_acc = round(lang_exact / n_eval, 4)
        avg_ms = round(lang_lat_ms / n_eval, 2)

        spec = LANGUAGE_BY_CODE.get(code)
        per_language[code] = {
            "code": code,
            "name": spec.name if spec else code,
            "native_name": spec.native_name if spec else code,
            "script": spec.script if spec else "Unknown",
            "evaluated_samples": len(eval_rows),
            "total_test_samples": len(rows),
            "validation_loss": round(lang_val_loss, 4),
            "test_loss": round(lang_test_loss, 4),
            "cer": cer,
            "exact_match_accuracy": exact_acc,
            "word_accuracy": exact_acc,
            "avg_inference_ms": avg_ms,
            "sample_predictions": sample_predictions,
        }

        total_chars += lang_chars
        total_edits += lang_edits
        total_exact += lang_exact
        total_examples += len(eval_rows)
        total_latency_ms += lang_lat_ms
        loss_sum += lang_test_loss
        val_loss_sum += lang_val_loss
        lang_count += 1
        print(
            f"[Eval] {code}: test_loss={lang_test_loss:.4f} | CER={cer:.4f} | "
            f"Exact={exact_acc*100:.1f}% | Latency={avg_ms:.1f} ms"
        )

    summary = {
        "decoding_method": decoding,
        "languages_evaluated": lang_count,
        "total_evaluated_samples": total_examples,
        "overall_validation_loss": round(val_loss_sum / max(1, lang_count), 4),
        "overall_test_loss": round(loss_sum / max(1, lang_count), 4),
        "overall_cer": round(total_edits / max(1, total_chars), 4),
        "overall_exact_match_accuracy": round(total_exact / max(1, total_examples), 4),
        "overall_word_accuracy": round(total_exact / max(1, total_examples), 4),
        "overall_avg_inference_ms": round(total_latency_ms / max(1, total_examples), 2),
        "per_language": per_language,
    }
    return summary
