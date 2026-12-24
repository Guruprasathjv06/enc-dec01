"""Project-relative configuration for the TranslitAI FastAPI backend."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

# Resolve workspace root from backend/app/core/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_path(env_key: str, default_rel: str) -> Path:
    val = os.getenv(env_key, default_rel)
    p = Path(val)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _default_db_path() -> Path:
    if os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"):
        return Path("/tmp/translitai.db")
    return _resolve_path("DATABASE_PATH", "backend/translitai.db")


class Settings:
    APP_NAME: str = os.getenv("APP_NAME", "TranslitAI")
    APP_ENV: str = os.getenv("APP_ENV", "development")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    MODEL_EXPORT_DIR: Path = _resolve_path("MODEL_EXPORT_DIR", "models/exports")
    DATABASE_PATH: Path = _default_db_path()
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL", f"sqlite:///{DATABASE_PATH.as_posix()}"
    )

    MAX_INPUT_LENGTH: int = int(os.getenv("MAX_INPUT_LENGTH", "64"))
    MAX_OUTPUT_LENGTH: int = int(os.getenv("MAX_OUTPUT_LENGTH", "64"))
    DEFAULT_DECODING: str = os.getenv("DEFAULT_DECODING", "beam_search")
    DEFAULT_BEAM_WIDTH: int = int(os.getenv("DEFAULT_BEAM_WIDTH", "4"))

    @property
    def cors_origins(self) -> List[str]:
        raw = os.getenv(
            "CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173",
        )
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


settings = Settings()
