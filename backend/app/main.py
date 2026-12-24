"""FastAPI application entrypoint for TranslitAI."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.core.config import settings
from backend.app.database.db import SessionLocal, init_db
from backend.app.database.models import ModelMetadataRecord
from backend.app.services.model_service import model_service

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("translitai")


_initialized = False


def ensure_initialized() -> None:
    global _initialized
    if _initialized:
        return
    init_db()
    model_service.load()
    logger.info("TranslitAI startup status: %s", model_service.model_status)
    db = SessionLocal()
    try:
        rec = ModelMetadataRecord(
            version=str(model_service.manifest.get("version") or "untrained"),
            status=model_service.model_status,
            parameter_count=int(model_service.model_config.get("parameter_count", 0)),
            details_json=json.dumps(
                {
                    "operational_languages": model_service.operational_languages,
                    "missing_artifacts": model_service.missing_artifacts,
                }
            ),
        )
        db.add(rec)
        db.commit()
    finally:
        db.close()
    _initialized = True


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_initialized()
    yield


app = FastAPI(
    title="TranslitAI API",
    description="Multilingual AI Transliteration powered by a Custom PyTorch Encoder-Decoder Transformer",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def _lazy_init_middleware(request, call_next):
    ensure_initialized()
    return await call_next(request)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)

_dist_dir = settings.MODEL_EXPORT_DIR.parents[1] / "frontend" / "dist"
if os.getenv("VERCEL") and _dist_dir.exists():
    _assets_dir = _dist_dir / "assets"
    if _assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(_assets_dir)), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa(full_path: str):
        candidate = _dist_dir / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(_dist_dir / "index.html"))
else:
    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "name": "TranslitAI Backend",
            "status": model_service.model_status,
            "docs": "/docs",
        }
