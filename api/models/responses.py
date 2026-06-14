"""
FastAPI response schemas — extend core/contracts.py for HTTP wire format.
Every top-level response carries a ProvenanceBlock.
"""
from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from core.contracts import ProvenanceBlock, StressLevel, PhenologyStage, CropClass


# ── Shared ────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    version: str
    timestamp: str


# ── /farm/{id}/summary ────────────────────────────────────────────────────────

class StressSummary(BaseModel):
    flag: bool
    probability: float
    level: StressLevel
    severity: float


class WaterBalance(BaseModel):
    depletion_mm: float
    raw_mm: float
    taw_mm: float
    ks: float
    deficit_mm: float   # depletion - RAW; negative = comfortable


class IrrigationSummary(BaseModel):
    irrigate: bool
    recommended_action: str
    depth_mm: float
    volume_liters_ha: float
    total_volume_m3: Optional[float] = None
    estimated_duration_h: float
    days_until_critical: int
    confidence: float
    reasoning: str


class FarmSummaryResponse(BaseModel):
    field_id: int
    query_date: str
    crop_class: CropClass
    current_stage: PhenologyStage
    stress: StressSummary
    water_balance: WaterBalance
    irrigation: IrrigationSummary
    provenance: ProvenanceBlock


# ── /field/{id}/explain ───────────────────────────────────────────────────────

class SHAPFeature(BaseModel):
    feature_name: str
    shap_value: float
    feature_value: float
    description: str


class ExplainResponse(BaseModel):
    field_id: int
    query_date: str
    crop_class: CropClass
    stage: PhenologyStage
    stress_probability: float
    top_drivers: List[SHAPFeature]
    interpretation: str
    provenance: ProvenanceBlock


# ── POST /analyze ─────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    aoi_name: str = Field(default="nizamabad_kharif2024", description="AOI identifier")
    run_date: str = Field(..., description="ISO date YYYY-MM-DD to run analysis for")
    n_fields: int = Field(default=5, ge=1, le=100, description="Number of fields to analyse")
    crop_classes: Optional[List[str]] = None


class AnalyzeJobResponse(BaseModel):
    job_id: str
    status: str          # queued | running | done | failed
    aoi_name: str
    run_date: str
    message: str
    provenance: ProvenanceBlock


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    aoi_name: str
    run_date: str
    result_summary: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str
    provenance: ProvenanceBlock


# ── /tiles/{layer}/{z}/{x}/{y} ────────────────────────────────────────────────

class TileMetadata(BaseModel):
    """Metadata for available tile layers — used in /tiles/metadata endpoint."""
    layer: str
    description: str
    cog_url: Optional[str] = None
    colormap: str
    units: str
    min_val: float
    max_val: float
    available: bool


TILE_LAYER_REGISTRY: Dict[str, TileMetadata] = {
    "crop_type": TileMetadata(
        layer="crop_type", description="Crop classification map (categorical)",
        colormap="Set1", units="class_id", min_val=0, max_val=8, available=False,
    ),
    "stress": TileMetadata(
        layer="stress", description="Moisture stress severity (0=none, 3=severe)",
        colormap="YlOrRd", units="severity", min_val=0, max_val=3, available=False,
    ),
    "phenology": TileMetadata(
        layer="phenology", description="Phenology stage index (0=germination … 4=harvest)",
        colormap="RdYlGn", units="stage_index", min_val=0, max_val=4, available=False,
    ),
    "irrigation": TileMetadata(
        layer="irrigation", description="Recommended irrigation depth (mm)",
        colormap="Blues", units="mm", min_val=0, max_val=60, available=False,
    ),
}
