"""End-to-end local training pipeline for TranslitAI."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from transformer.model import MultilingualTransliterationTransformer, TransformerConfig
from transformer.tokenizer import CharTokenizer
from training.checkpoint_manager import CheckpointManager
from training.config import (
    LANGUAGE_REGISTRY,
    detect_hardware,
    select_training_config,
    write_hardware_report,
)
from training.dataset import TransliterationDataset, collate_transliteration_batch
from training.dataset_loader import acquire_datasets
from training.evaluator import evaluate_multilingual_model
from training.export_model import export_model_artifacts
from training.preprocessing import preprocess_multilingual_datasets
from training.trainer import TranslitTrainer


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_pipeline(
    smoke_test: bool = False,
    resume: bool = False,
    epochs: Optional[int] = None,
    max_train_per_lang: Optional[int] = None,
    batch_size: Optional[int] = None,
    languages: Optional[List[str]] = None,
    skip_download: bool = False,
) -> None:
    print("=== TranslitAI Local Training Pipeline ===")
    hardware = detect_hardware()
    config = select_training_config(hardware, smoke_test=smoke_test)
    if epochs is not None:
        config.epochs = epochs
    if max_train_per_lang is not None:
        config.max_train_per_lang = max_train_per_lang
    if batch_size is not None:
        config.batch_size = batch_size

    set_seed(config.seed)
    write_hardware_report(hardware, config, Path("docs/hardware_report.md"))
    print(f"[Hardware] Device={config.device} | Cores={hardware['cpu_cores']} | Avail RAM={hardware['available_ram_gb']} GB")

    selected_specs = (
        [lang for lang in LANGUAGE_REGISTRY if lang.code in set(languages)]
        if languages
        else LANGUAGE_REGISTRY
    )

    manifest_path = Path("datasets/dataset_availability.json")
    if skip_download and manifest_path.exists():
        availability = json.loads(manifest_path.read_text(encoding="utf-8"))
        if languages:
            lang_set = set(languages)
            availability = [a for a in availability if a["code"] in lang_set]
    else:
        availability = acquire_datasets(
            raw_root=Path("datasets/raw"),
            languages=selected_specs,
            report_path=Path("docs/dataset_report.md"),
            manifest_path=manifest_path,
        )

    print("[Preprocess] Cleaning, deduplicating, and building shared vocabulary...")
    stats = preprocess_multilingual_datasets(
        availability_manifest=availability,
        processed_root=Path("datasets/processed"),
        max_train_per_lang=config.max_train_per_lang,
        max_val_per_lang=config.max_val_per_lang,
        max_test_per_lang=config.max_test_per_lang,
        max_seq_len=config.max_seq_len,
        seed=config.seed,
    )
    print(
        f"[Preprocess] Active languages: {stats['num_languages']} | "
        f"Train={stats['total_train']} | Val={stats['total_validation']} | "
        f"Test={stats['total_test']} | Vocab={stats['vocab_size']}"
    )

    processed_root = Path("datasets/processed")
    tokenizer = CharTokenizer.load(processed_root / "vocab.json")
    active_langs = stats["active_languages"]

    train_ds = TransliterationDataset(
        processed_root / "train",
        tokenizer=tokenizer,
        max_seq_len=config.max_seq_len,
        languages=active_langs,
    )
    val_ds = TransliterationDataset(
        processed_root / "validation",
        tokenizer=tokenizer,
        max_seq_len=config.max_seq_len,
        languages=active_langs,
    )

    batch_sampler = train_ds.build_balanced_bucket_sampler(
        batch_size=config.batch_size,
        temperature=config.temperature,
        seed=config.seed,
    )
    train_loader = DataLoader(
        train_ds,
        batch_sampler=batch_sampler,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        collate_fn=lambda b: collate_transliteration_batch(b, pad_idx=tokenizer.pad_id),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        collate_fn=lambda b: collate_transliteration_batch(b, pad_idx=tokenizer.pad_id),
    )

    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=config.d_model,
        num_heads=config.num_heads,
        num_encoder_layers=config.num_encoder_layers,
        num_decoder_layers=config.num_decoder_layers,
        d_ff=config.d_ff,
        dropout=config.dropout,
        max_seq_len=config.max_seq_len,
        pad_idx=tokenizer.pad_id,
    )
    model = MultilingualTransliterationTransformer(model_cfg)
    print(f"[Model] Custom Transformer initialized with {model.parameter_count():,} parameters.")

    trainer = TranslitTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        pad_idx=tokenizer.pad_id,
        checkpoint_dir=Path("models/checkpoints"),
    )
    history = trainer.fit(resume=resume)

    # Load best checkpoint for evaluation & export
    best_ckpt = CheckpointManager(Path("models/checkpoints")).load_best(map_location=config.device)
    if best_ckpt is not None:
        model.load_state_dict(best_ckpt["model_state_dict"])

    print("[Evaluate] Running per-language held-out test evaluation...")
    eval_report = evaluate_multilingual_model(
        model=model,
        tokenizer=tokenizer,
        processed_root=processed_root,
        languages=active_langs,
        max_seq_len=config.max_seq_len,
        max_eval_samples_per_lang=80 if smoke_test else 100,
        decoding="greedy",
        device=config.device,
    )

    # Load full availability manifest so untrained languages are still accurately listed
    full_avail = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else availability
    )
    manifest = export_model_artifacts(
        model=model,
        tokenizer=tokenizer,
        training_config=config.to_dict(),
        training_history=history,
        evaluation_report=eval_report,
        availability_manifest=full_avail,
        dataset_stats=stats,
        export_dir=Path("models/exports"),
        version="1.0.0-smoke" if smoke_test else "1.0.0",
    )
    print(f"[Done] Manifest status: {manifest['status']} | Operational: {len(manifest['operational_languages'])} languages")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TranslitAI Multilingual Transformer locally")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast validation training")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-train-per-lang", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--languages", nargs="*", default=None)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    run_pipeline(
        smoke_test=args.smoke_test,
        resume=args.resume,
        epochs=args.epochs,
        max_train_per_lang=args.max_train_per_lang,
        batch_size=args.batch_size,
        languages=args.languages,
        skip_download=args.skip_download,
    )


if __name__ == "__main__":
    main()
