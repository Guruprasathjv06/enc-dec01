"""FastAPI REST endpoints for TranslitAI."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.database.db import get_db
from backend.app.database.models import AppSetting, TransliterationHistory
from backend.app.schemas.api import (
    AppSettingsPayload,
    AttentionRequest,
    BatchTransliterateRequest,
    BatchTransliterateResponse,
    HealthResponse,
    HistoryCreateRequest,
    HistoryItemResponse,
    TransliterateRequest,
    TransliterateResponse,
)
from backend.app.services.model_service import model_service

router = APIRouter(prefix="/api", tags=["TranslitAI"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_status=model_service.model_status,
        model_loaded=model_service.loaded,
        device=str(model_service.device),
        model_version=model_service.manifest.get("version"),
        operational_languages=model_service.operational_languages,
        missing_artifacts=model_service.missing_artifacts,
        details={
            "load_error": model_service.load_error,
            "export_dir": str(model_service.export_dir.as_posix()),
        },
    )


@router.get("/languages")
def get_languages() -> Dict[str, Any]:
    return {
        "model_status": model_service.model_status,
        "total_languages": len(model_service.languages),
        "operational_count": len(model_service.operational_languages),
        "languages": model_service.languages,
    }


@router.get("/model-info")
def get_model_info() -> Dict[str, Any]:
    transformer_cfg = model_service.model_config.get("transformer", {})
    training_cfg = model_service.model_config.get("training", {})
    return {
        "model_status": model_service.model_status,
        "model_loaded": model_service.loaded,
        "device": str(model_service.device),
        "version": model_service.manifest.get("version"),
        "architecture": model_service.model_config.get(
            "architecture", "MultilingualTransliterationTransformer"
        ),
        "parameter_count": model_service.model_config.get("parameter_count", 0),
        "trainable_parameter_count": model_service.model_config.get(
            "trainable_parameter_count", 0
        ),
        "vocab_size": (
            model_service.tokenizer.vocab_size if model_service.tokenizer is not None else 0
        ),
        "transformer_config": transformer_cfg,
        "training_config": training_cfg,
        "manifest": model_service.manifest,
        "missing_artifacts": model_service.missing_artifacts,
        "load_error": model_service.load_error,
    }


@router.get("/evaluation")
def get_evaluation() -> Dict[str, Any]:
    if not model_service.loaded:
        return {
            "model_status": model_service.model_status,
            "available": False,
            "missing_artifacts": model_service.missing_artifacts,
            "training_history": [],
            "evaluation": None,
        }
    return {
        "model_status": model_service.model_status,
        "available": True,
        **model_service.evaluation,
    }


@router.post("/transliterate", response_model=TransliterateResponse)
def transliterate_text(
    payload: TransliterateRequest,
    db: Session = Depends(get_db),
) -> TransliterateResponse:
    try:
        result = model_service.transliterate(
            text=payload.text,
            target_language=payload.target_language,
            decoding=payload.decoding,
            beam_width=payload.beam_width,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if payload.save_history:
        record = TransliterationHistory(
            input_text=result["input"],
            target_language=result["target_language"],
            target_language_name=result["target_language_name"],
            output_text=result["output"],
            decoding=result["decoding"],
            beam_width=result["beam_width"],
            inference_time_ms=result["inference_time_ms"],
            model_version=result["model_version"],
        )
        db.add(record)
        db.commit()

    return TransliterateResponse(**result)


@router.post("/transliterate/batch", response_model=BatchTransliterateResponse)
def transliterate_batch(payload: BatchTransliterateRequest) -> BatchTransliterateResponse:
    t0 = time.perf_counter()
    results: List[TransliterateResponse] = []
    for item in payload.items:
        try:
            res = model_service.transliterate(
                text=item.text.strip(),
                target_language=item.target_language.strip().lower(),
                decoding=payload.decoding,
                beam_width=payload.beam_width,
            )
            results.append(TransliterateResponse(**res))
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return BatchTransliterateResponse(results=results, total_inference_time_ms=total_ms)


@router.post("/attention")
def inspect_attention_post(payload: AttentionRequest) -> Dict[str, Any]:
    try:
        return model_service.inspect_attention(
            text=payload.text.strip(),
            target_language=payload.target_language.strip().lower(),
            decoding=payload.decoding,
            beam_width=payload.beam_width,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/attention")
def inspect_attention_get(
    text: str = Query(..., min_length=1, max_length=64),
    target_language: str = Query(..., min_length=2, max_length=10),
    decoding: str = Query(default="greedy"),
    beam_width: int = Query(default=4, ge=1, le=8),
) -> Dict[str, Any]:
    if decoding not in ("greedy", "beam_search"):
        raise HTTPException(status_code=400, detail="decoding must be 'greedy' or 'beam_search'.")
    try:
        return model_service.inspect_attention(
            text=text.strip(),
            target_language=target_language.strip().lower(),
            decoding=decoding,
            beam_width=beam_width,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/history", response_model=List[HistoryItemResponse])
def list_history(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> List[HistoryItemResponse]:
    rows = (
        db.query(TransliterationHistory)
        .order_by(desc(TransliterationHistory.id))
        .limit(limit)
        .all()
    )
    return [HistoryItemResponse.model_validate(r) for r in rows]


@router.post("/history", response_model=HistoryItemResponse)
def create_history(
    payload: HistoryCreateRequest,
    db: Session = Depends(get_db),
) -> HistoryItemResponse:
    row = TransliterationHistory(**payload.model_dump())
    db.add(row)
    db.commit()
    db.refresh(row)
    return HistoryItemResponse.model_validate(row)


@router.delete("/history")
def clear_history(db: Session = Depends(get_db)) -> Dict[str, Any]:
    deleted = db.query(TransliterationHistory).delete()
    db.commit()
    return {"deleted": deleted}


@router.get("/settings", response_model=AppSettingsPayload)
def get_settings(db: Session = Depends(get_db)) -> AppSettingsPayload:
    row = db.query(AppSetting).filter(AppSetting.key == "preferences").first()
    if row is None:
        return AppSettingsPayload()
    return AppSettingsPayload(**json.loads(row.value))


@router.put("/settings", response_model=AppSettingsPayload)
def update_settings(
    payload: AppSettingsPayload,
    db: Session = Depends(get_db),
) -> AppSettingsPayload:
    row = db.query(AppSetting).filter(AppSetting.key == "preferences").first()
    serialized = payload.model_dump_json()
    if row is None:
        row = AppSetting(key="preferences", value=serialized)
        db.add(row)
    else:
        row.value = serialized
    db.commit()
    return payload
