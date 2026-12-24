# TranslitAI — Multilingual AI Transliteration Platform

TranslitAI is a full-stack NLP platform that converts Romanized text into the native scripts of 21 Indian languages using a **custom PyTorch Encoder–Decoder Transformer** built from scratch and trained locally on **AI4Bharat Aksharantar**.

## Core Capabilities

- **Custom PyTorch Encoder–Decoder Transformer** (`transformer/`): character embeddings, sinusoidal positional encoding, scaled dot-product attention, multi-head self-attention, masked causal decoder self-attention, encoder–decoder cross-attention, greedy decoding, and beam search.
- **Automated Multilingual Dataset Pipeline** (`training/dataset_loader.py`, `training/preprocessing.py`): automatic discovery, download, caching, Unicode NFC normalization, deduplication, zero-leakage train/val/test splitting, and temperature-balanced sampling across all 21 Aksharantar languages.
- **Local Hardware-Adaptive Training Engine** (`training/train.py`, `training/trainer.py`): hardware detection, AdamW + cosine learning-rate scheduling, label smoothing, gradient clipping, early stopping, checkpoint recovery, per-language CER & exact-match evaluation, and artifact export/verification.
- **FastAPI + SQLite Backend** (`backend/`): loads exported weights once at startup, serves transliteration, batch transliteration, attention inspection, evaluation metrics, language registry, and SQLite-persisted history/settings.
- **React + TypeScript + Tailwind Frontend** (`frontend/`): Home, Transliteration Studio, Language Explorer, Model Dashboard, Evaluation Dashboard, Interactive Transformer Lab (real heatmaps & autoregressive step trace), History, and About.

## Project Structure

- `transformer/` — Custom PyTorch Encoder, Decoder, Attention, Masks, Tokenizer, and Model
- `training/` — Hardware config, Aksharantar downloader, preprocessing, trainer, evaluator, exporter
- `backend/` — FastAPI application, SQLAlchemy SQLite models, inference & attention service
- `frontend/` — React + TypeScript + Vite + Tailwind + Recharts + Framer Motion UI
- `tests/` — Automated unit, gradient, checkpoint, API, and end-to-end inference tests
- `docs/` — Architecture, hardware report, dataset report, guides, and verification reports

## Windows Setup & Execution Commands

### 1. Install Backend & Training Dependencies

```powershell
python -m pip install -r backend/requirements.txt
python -m pip install datasets huggingface_hub pandas scikit-learn matplotlib pytest
```

### 2. Detect Hardware & Train Locally

```powershell
python -m scripts.detect_hardware
python -m training.train --smoke-test --languages ta hi te
python -m training.train
```

### 3. Start FastAPI Backend

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### 4. Start React Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`.

### 5. Run Automated Tests

```powershell
python -m pytest tests -v
```
