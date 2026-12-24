# Deployment Guide

## Architecture Separation

- **Frontend**: Static Vite + React bundle (`frontend/dist/`), deployable to **Vercel** (`frontend/vercel.json` included) or **Netlify**.
- **Backend**: Python FastAPI (`backend/app/main.py`), deployable to **Render** (`backend/render.yaml` included) or any container/Python host.
- **Model Artifacts**: Stored outside Git (`models/exports/`). Mount a persistent volume or download artifacts during build/startup.
- **Database**: Local SQLite (`backend/translitai.db`) via SQLAlchemy; for multi-instance production hosting, set `DATABASE_URL` to a managed PostgreSQL instance or mount a persistent disk for SQLite.

## Environment Variables

Configure via `.env` (see `.env.example`):
- `VITE_API_BASE_URL`: Public URL of the deployed FastAPI backend.
- `CORS_ORIGINS`: Comma-separated list of allowed frontend origins.
- `MODEL_EXPORT_DIR`: Relative or mounted path to exported model artifacts.
- `DATABASE_URL`: SQLAlchemy connection string.
