"""Checkpoint management for TranslitAI local training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


class CheckpointManager:
    """Saves, loads, and manages latest and best training checkpoints."""

    def __init__(self, checkpoint_dir: Path = Path("models/checkpoints")) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.last_path = self.checkpoint_dir / "last.pt"
        self.best_path = self.checkpoint_dir / "best.pt"

    def save(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        epoch: int,
        best_val_loss: float,
        history: list[Dict[str, Any]],
        model_config: Dict[str, Any],
        training_config: Dict[str, Any],
        is_best: bool,
    ) -> Path:
        payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "best_val_loss": best_val_loss,
            "history": history,
            "model_config": model_config,
            "training_config": training_config,
        }
        torch.save(payload, self.last_path)
        if is_best:
            torch.save(payload, self.best_path)
        return self.best_path if is_best else self.last_path

    def load_latest(self, map_location: str | torch.device = "cpu") -> Optional[Dict[str, Any]]:
        if not self.last_path.exists():
            return None
        return torch.load(self.last_path, map_location=map_location, weights_only=False)

    def load_best(self, map_location: str | torch.device = "cpu") -> Optional[Dict[str, Any]]:
        if not self.best_path.exists():
            return None
        return torch.load(self.best_path, map_location=map_location, weights_only=False)
