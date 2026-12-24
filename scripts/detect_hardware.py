"""Run local hardware detection and generate docs/hardware_report.md."""

from __future__ import annotations

import json
from pathlib import Path

from training.config import detect_hardware, select_training_config, write_hardware_report


def main() -> None:
    hw = detect_hardware()
    cfg = select_training_config(hw, smoke_test=False)
    write_hardware_report(hw, cfg, Path("docs/hardware_report.md"))
    print("Hardware detected:")
    print(json.dumps(hw, indent=2))
    print("\nSelected training config:")
    print(json.dumps(cfg.to_dict(), indent=2))


if __name__ == "__main__":
    main()
