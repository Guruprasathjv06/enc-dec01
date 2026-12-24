# TranslitAI Local Training Guide

## Prerequisites (Windows)

```powershell
python -m pip install -r backend/requirements.txt
python -m pip install datasets huggingface_hub pandas scikit-learn matplotlib pytest
```

## 1. Detect Local Hardware

```powershell
python -m scripts.detect_hardware
```

This inspects OS, CPU, RAM, disk space, and CUDA availability, then writes `docs/hardware_report.md`.

## 2. Smoke-Test End-to-End Pipeline

Validate dataset acquisition, preprocessing, custom Transformer forward/backward pass, checkpointing, evaluation, and export on a fast subset:

```powershell
python -m training.train --smoke-test --languages ta hi te
```

## 3. Full Locally Feasible Multilingual Training

Train across all discovered Aksharantar languages using the hardware-adapted configuration (temperature-balanced sampling `T=0.5`, AdamW `lr=5e-4`, cosine schedule, label smoothing `0.05`, gradient clipping `1.0`, early stopping):

```powershell
python -m training.train
```

To resume from `models/checkpoints/last.pt`:

```powershell
python -m training.train --resume
```

## 4. Outputs Produced

- `models/checkpoints/best.pt`, `models/checkpoints/last.pt`, `models/checkpoints/training_history.json`
- `docs/training_curves.png`
- `models/exports/multilingual_transformer.pt`
- `models/exports/vocab.json`
- `models/exports/model_config.json`
- `models/exports/languages.json`
- `models/exports/evaluation.json`
- `models/exports/model_manifest.json`
