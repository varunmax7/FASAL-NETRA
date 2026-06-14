"""
SQLAlchemy ORM models — mirror the PostGIS schema in docker/init_db.sql.
Uses Python-side timestamp defaults for SQLite/aiosqlite test compatibility.
PostgreSQL production uses the same defaults (no server_default needed).
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean, Date, DateTime, Float, ForeignKey,
    Integer, String, Text, JSON,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from api.db.session import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Field(Base):
    __tablename__ = "fields"

    field_id:     Mapped[int]          = mapped_column(Integer, primary_key=True)
    geom:         Mapped[str | None]   = mapped_column(Text, nullable=True)
    crop_class:   Mapped[str]          = mapped_column(String(64), nullable=False)
    sowing_date:  Mapped[date | None]  = mapped_column(Date, nullable=True)
    harvest_date: Mapped[date | None]  = mapped_column(Date, nullable=True)
    mandal:       Mapped[str | None]   = mapped_column(String(128), nullable=True)
    source:       Mapped[str | None]   = mapped_column(String(64), nullable=True)
    confidence:   Mapped[float]        = mapped_column(Float, default=1.0)
    created_at:   Mapped[datetime]     = mapped_column(DateTime(timezone=True), default=_now)

    predictions: Mapped[list["FieldPredictionRow"]] = relationship(back_populates="field")
    advisories:  Mapped[list["AdvisoryPrescriptionRow"]] = relationship(back_populates="field")


class FieldPredictionRow(Base):
    __tablename__ = "field_predictions"

    id:             Mapped[int]          = mapped_column(Integer, primary_key=True, autoincrement=True)
    field_id:       Mapped[int]          = mapped_column(Integer, ForeignKey("fields.field_id"))
    composite_date: Mapped[date]         = mapped_column(Date, nullable=False)
    stage:          Mapped[str | None]   = mapped_column(String(32))
    stage_index:    Mapped[int | None]   = mapped_column(Integer)
    lswi_z:         Mapped[float | None] = mapped_column(Float)
    ndwi_z:         Mapped[float | None] = mapped_column(Float)
    stress_flag:    Mapped[bool]         = mapped_column(Boolean, default=False)
    stress_prob:    Mapped[float | None] = mapped_column(Float)
    severity:       Mapped[float | None] = mapped_column(Float)
    crop_prob:      Mapped[float | None] = mapped_column(Float)
    gate_value:     Mapped[float | None] = mapped_column(Float)
    model_version:  Mapped[str | None]   = mapped_column(String(32))
    created_at:     Mapped[datetime]     = mapped_column(DateTime(timezone=True), default=_now)

    field: Mapped["Field"] = relationship(back_populates="predictions")


class AdvisoryPrescriptionRow(Base):
    __tablename__ = "advisory_prescriptions"

    id:                   Mapped[int]          = mapped_column(Integer, primary_key=True, autoincrement=True)
    field_id:             Mapped[int]          = mapped_column(Integer, ForeignKey("fields.field_id"))
    decision_date:        Mapped[date]         = mapped_column(Date, nullable=False)
    irrigate:             Mapped[bool]         = mapped_column(Boolean, nullable=False)
    depth_mm:             Mapped[float | None] = mapped_column(Float)
    volume_liters_ha:     Mapped[float | None] = mapped_column(Float)
    days_until_critical:  Mapped[int | None]   = mapped_column(Integer)
    current_depletion_mm: Mapped[float | None] = mapped_column(Float)
    raw_mm:               Mapped[float | None] = mapped_column(Float)
    taw_mm:               Mapped[float | None] = mapped_column(Float)
    stress_flag:          Mapped[bool | None]  = mapped_column(Boolean)
    stage:                Mapped[str | None]   = mapped_column(String(32))
    ks:                   Mapped[float | None] = mapped_column(Float)
    confidence:           Mapped[float | None] = mapped_column(Float)
    reasoning:            Mapped[str | None]   = mapped_column(Text)
    provenance:           Mapped[Any]          = mapped_column(JSON, nullable=True)
    created_at:           Mapped[datetime]     = mapped_column(DateTime(timezone=True), default=_now)

    field: Mapped["Field"] = relationship(back_populates="advisories")


class AnalysisJob(Base):
    __tablename__ = "analysis_jobs"

    job_id:     Mapped[str]          = mapped_column(String(64), primary_key=True)
    aoi_name:   Mapped[str]          = mapped_column(String(128))
    run_date:   Mapped[str]          = mapped_column(String(16))
    status:     Mapped[str]          = mapped_column(String(32), default="queued")
    result:     Mapped[Any]          = mapped_column(JSON, nullable=True)
    error:      Mapped[str | None]   = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime]     = mapped_column(DateTime(timezone=True), default=_now)
    updated_at: Mapped[datetime]     = mapped_column(DateTime(timezone=True), default=_now)
