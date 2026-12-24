"""Local PyTorch training engine with AMP, scheduling, early stopping, and checkpoint recovery."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from transformer.model import MultilingualTransliterationTransformer
from training.checkpoint_manager import CheckpointManager
from training.config import TrainingConfig

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class TranslitTrainer:
    """Trains the shared multilingual Encoder-Decoder Transformer locally."""

    def __init__(
        self,
        model: MultilingualTransliterationTransformer,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        pad_idx: int = 0,
        checkpoint_dir: Path = Path("models/checkpoints"),
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = torch.device(config.device)
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss(ignore_index=pad_idx, label_smoothing=0.0)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        total_steps = max(1, len(train_loader) * config.epochs)
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=max(config.learning_rate, 0.0022),
            total_steps=total_steps,
            pct_start=0.12,
            anneal_strategy="cos",
        )
        self.use_amp = bool(config.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.ckpt_manager = CheckpointManager(checkpoint_dir=checkpoint_dir)

        self.start_epoch = 1
        self.best_val_loss = float("inf")
        self.history: List[Dict[str, Any]] = []

    def try_resume(self) -> bool:
        ckpt = self.ckpt_manager.load_latest(map_location=self.device)
        if ckpt is None:
            return False
        if ckpt.get("model_config") != self.model.config.to_dict():
            print("[Trainer] Existing checkpoint architecture differs; starting fresh.")
            return False
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        self.start_epoch = int(ckpt["epoch"]) + 1
        self.best_val_loss = float(ckpt["best_val_loss"])
        self.history = list(ckpt.get("history", []))
        print(
            f"[Trainer] Resumed from epoch {ckpt['epoch']} "
            f"(best_val_loss={self.best_val_loss:.4f})."
        )
        return True

    def _train_epoch(self, epoch: int) -> tuple[float, Dict[str, int]]:
        self.model.train()
        total_loss = 0.0
        total_batches = len(self.train_loader)
        lang_counter: Counter[str] = Counter()
        log_interval = max(1, total_batches // 5)

        for batch_idx, batch in enumerate(self.train_loader, start=1):
            src = batch["src"].to(self.device)
            tgt_in = batch["tgt_input"].to(self.device)
            tgt_out = batch["tgt_output"].to(self.device)
            lang_counter.update(batch["languages"])

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                out = self.model(src, tgt_in)
                logits = out["logits"]
                loss = self.criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            total_loss += float(loss.item())

            if batch_idx % log_interval == 0 or batch_idx == total_batches:
                avg_so_far = total_loss / batch_idx
                lr = self.optimizer.param_groups[0]["lr"]
                print(
                    f"  Epoch {epoch}/{self.config.epochs} | Batch {batch_idx}/{total_batches} "
                    f"| Train Loss: {avg_so_far:.4f} | LR: {lr:.6f}"
                )

        return total_loss / max(1, total_batches), dict(lang_counter.most_common(6))

    @torch.no_grad()
    def evaluate_loss(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        total_batches = len(loader)
        for batch in loader:
            src = batch["src"].to(self.device)
            tgt_in = batch["tgt_input"].to(self.device)
            tgt_out = batch["tgt_output"].to(self.device)
            out = self.model(src, tgt_in)
            logits = out["logits"]
            loss = self.criterion(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
            total_loss += float(loss.item())
        return total_loss / max(1, total_batches)

    def fit(self, resume: bool = False) -> List[Dict[str, Any]]:
        if resume:
            self.try_resume()

        patience_counter = 0
        train_start = time.perf_counter()

        for epoch in range(self.start_epoch, self.config.epochs + 1):
            epoch_start = time.perf_counter()
            train_loss, top_sampled = self._train_epoch(epoch)
            val_loss = self.evaluate_loss(self.val_loader)
            current_lr = self.optimizer.param_groups[0]["lr"]
            epoch_sec = time.perf_counter() - epoch_start

            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                patience_counter = 0
                ckpt_status = "Saved NEW BEST checkpoint"
            else:
                patience_counter += 1
                ckpt_status = f"Saved last checkpoint (patience {patience_counter}/{self.config.early_stopping_patience})"

            record = {
                "epoch": epoch,
                "train_loss": round(train_loss, 5),
                "val_loss": round(val_loss, 5),
                "learning_rate": round(current_lr, 7),
                "epoch_seconds": round(epoch_sec, 2),
                "total_elapsed_seconds": round(time.perf_counter() - train_start, 2),
                "top_sampled_languages": top_sampled,
                "is_best": is_best,
            }
            self.history.append(record)

            self.ckpt_manager.save(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                best_val_loss=self.best_val_loss,
                history=self.history,
                model_config=self.model.config.to_dict(),
                training_config=self.config.to_dict(),
                is_best=is_best,
            )

            print(
                f"[Epoch {epoch}/{self.config.epochs}] "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"lr={current_lr:.6f} | time={epoch_sec:.1f}s | {ckpt_status}"
            )

            if patience_counter >= self.config.early_stopping_patience:
                print(f"[Trainer] Early stopping triggered at epoch {epoch}.")
                break

        history_path = self.ckpt_manager.checkpoint_dir / "training_history.json"
        history_path.write_text(json.dumps(self.history, indent=2), encoding="utf-8")
        self._plot_curves(Path("docs/training_curves.png"))
        return self.history

    def _plot_curves(self, out_path: Path) -> None:
        if not self.history:
            return
        out_path.parent.mkdir(parents=True, exist_ok=True)
        epochs = [h["epoch"] for h in self.history]
        train_losses = [h["train_loss"] for h in self.history]
        val_losses = [h["val_loss"] for h in self.history]

        plt.figure(figsize=(8, 4.5))
        plt.plot(epochs, train_losses, marker="o", label="Train Loss")
        plt.plot(epochs, val_losses, marker="s", label="Validation Loss")
        plt.title("TranslitAI Multilingual Transformer Training Progress")
        plt.xlabel("Epoch")
        plt.ylabel("Cross-Entropy Loss")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
