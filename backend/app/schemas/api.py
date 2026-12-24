"""Pydantic v2 request and response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class TransliterateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=64, description="Romanized input text")
    target_language: str = Field(..., min_length=2, max_length=10, description="Target language ISO code")
    decoding: Literal["greedy", "beam_search"] = Field(default="beam_search")
    beam_width: int = Field(default=4, ge=1, le=8)
    save_history: bool = Field(default=True)

    @field_validator("text")
    @classmethod
    def validate_text(cls, v: str) -> str:
        cleaned = " ".join(v.strip().split())
        if not cleaned:
            raise ValueError("Input text cannot be blank.")
        return cleaned

    @field_validator("target_language")
    @classmethod
    def validate_lang(cls, v: str) -> str:
        return v.strip().lower()


class TransliterateResponse(BaseModel):
    input: str
    target_language: str
    target_language_name: str
    native_script: str
    output: str
    inference_time_ms: float
    model_version: str
    decoding: str
    beam_width: int


class BatchTransliterateItem(BaseModel):
    text: str = Field(..., min_length=1, max_length=64)
    target_language: str = Field(..., min_length=2, max_length=10)


class BatchTransliterateRequest(BaseModel):
    items: List[BatchTransliterateItem] = Field(..., min_length=1, max_length=32)
    decoding: Literal["greedy", "beam_search"] = Field(default="greedy")
    beam_width: int = Field(default=4, ge=1, le=8)


class BatchTransliterateResponse(BaseModel):
    results: List[TransliterateResponse]
    total_inference_time_ms: float


class AttentionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=64)
    target_language: str = Field(..., min_length=2, max_length=10)
    decoding: Literal["greedy", "beam_search"] = Field(default="greedy")
    beam_width: int = Field(default=4, ge=1, le=8)


class HistoryCreateRequest(BaseModel):
    input_text: str = Field(..., min_length=1, max_length=128)
    target_language: str = Field(..., min_length=2, max_length=10)
    target_language_name: str = Field(..., min_length=1, max_length=64)
    output_text: str = Field(..., min_length=1, max_length=256)
    decoding: str = Field(default="beam_search")
    beam_width: int = Field(default=4)
    inference_time_ms: float = Field(default=0.0)
    model_version: str = Field(default="1.0.0")


class HistoryItemResponse(BaseModel):
    id: int
    input_text: str
    target_language: str
    target_language_name: str
    output_text: str
    decoding: str
    beam_width: int
    inference_time_ms: float
    model_version: str
    created_at: datetime

    model_config = {"from_attributes": True}


class AppSettingsPayload(BaseModel):
    default_language: str = "ta"
    default_decoding: Literal["greedy", "beam_search"] = "beam_search"
    default_beam_width: int = Field(default=4, ge=1, le=8)


class HealthResponse(BaseModel):
    status: str
    model_status: str
    model_loaded: bool
    device: str
    model_version: Optional[str] = None
    operational_languages: List[str]
    missing_artifacts: List[str]
    details: Optional[Dict[str, Any]] = None
