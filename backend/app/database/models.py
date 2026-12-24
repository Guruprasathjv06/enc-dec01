"""SQLAlchemy ORM models for history, settings, and model metadata."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.database.db import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class TransliterationHistory(Base):
    __tablename__ = "transliteration_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    input_text: Mapped[str] = mapped_column(String(128), nullable=False)
    target_language: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    target_language_name: Mapped[str] = mapped_column(String(64), nullable=False)
    output_text: Mapped[str] = mapped_column(String(256), nullable=False)
    decoding: Mapped[str] = mapped_column(String(32), nullable=False, default="beam_search")
    beam_width: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    inference_time_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False, default="1.0.0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)


class AppSetting(Base):
    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class ModelMetadataRecord(Base):
    __tablename__ = "model_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(64), nullable=False)
    parameter_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    details_json: Mapped[str] = mapped_column(Text, nullable=False, default="{}")
    recorded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
