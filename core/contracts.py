"""
FASAL-NETRA — Data Contracts (Pydantic v2).

Every agent-to-agent handoff is validated against one of these models.
The DoD gate rule (CLAUDE.md §4) requires the gate-out artifact of each
phase to deserialise cleanly against its contract before the next phase starts.

Design principle: contracts-first.
  → Every artifact is testable in isolation against a fixture.
  → No agent needs to read another agent's source code — only the contract.
  → Changes to internal implementation are safe as long as the contract is met.

All models carry four lineage fields:
  source          : list of data source identifiers
  acquisition_date: ISO date when the data was acquired / generated
  model_version   : semantic version of the producing model / pipeline
  confidence      : [0.0, 1.0] overall confidence in this artifact
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Shared enumerations ───────────────────────────────────────────────────────

class CropClass(str, Enum):
    paddy_rice       = "paddy_rice"
    wheat            = "wheat"
    sugarcane        = "sugarcane"
    cotton           = "cotton"
    groundnut        = "groundnut"
    maize            = "maize"
    soybean          = "soybean"
    fallow           = "fallow"
    non_agricultural = "non_agricultural"


class PhenologyStage(str, Enum):
    germination   = "germination"
    vegetative    = "vegetative"
    reproductive  = "reproductive"
    maturation    = "maturation"
    harvest       = "harvest"

    @classmethod
    def order(cls) -> List["PhenologyStage"]:
        return [cls.germination, cls.vegetative, cls.reproductive, cls.maturation, cls.harvest]

    def index(self) -> int:
        return self.order().index(self)


class StressLevel(str, Enum):
    none     = "none"      # severity 0
    mild     = "mild"      # severity 1
    moderate = "moderate"  # severity 2
    severe   = "severe"    # severity 3


class LabelSource(str, Enum):
    survey               = "survey"
    visual_interpretation = "visual_interpretation"
    weak_label           = "weak_label"
    ndwi_anomaly         = "ndwi_anomaly"
    farmer_report        = "farmer_report"


# ── Provenance block (attached to every artifact) ─────────────────────────────

class ProvenanceBlock(BaseModel):
    """
    Lineage metadata attached to every FASAL-NETRA artifact.
    Satisfies CLAUDE.md §4 rule 3 (provenance on every response).
    """
    sources: List[str] = Field(
        ...,
        description="List of data source identifiers (e.g. 'Sentinel-2 L2A (Copernicus)').",
        min_length=1,
    )
    acquisition_date: str = Field(
        ...,
        description="ISO date of the earliest data acquisition used in this artifact.",
        pattern=r"^\d{4}-\d{2}-\d{2}$",
    )
    model_version: str = Field(
        ...,
        description="Semantic version of the producing pipeline or model.",
        pattern=r"^v?\d+\.\d+\.\d+$",
    )
    confidence: float = Field(
        ...,
        description="Overall confidence in this artifact [0.0, 1.0].",
        ge=0.0,
        le=1.0,
    )
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        description="ISO 8601 UTC timestamp when this artifact was generated.",
    )
    extra: Dict[str, Any] = Field(
        default_factory=dict,
        description="Additional provenance key-values (e.g. mlflow_run_id).",
    )

    @field_validator("acquisition_date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        date.fromisoformat(v)   # raises ValueError if invalid
        return v


# ── Phase 1 gate-out: ARC Manifest ───────────────────────────────────────────

class ARCManifest(BaseModel):
    """
    Describes the Analysis-Ready Cube Zarr store produced by A1.

    Gate-out artifact for Phase 1.
    Gate-in validation for Phases 3, 4, 5.
    """
    zarr_path: str = Field(..., description="Absolute path to the .zarr store.")
    aoi_name: str  = Field(..., description="AOI identifier (e.g. 'nizamabad_kharif2024').")
    bbox: Tuple[float, float, float, float] = Field(
        ..., description="(min_lon, min_lat, max_lon, max_lat) WGS-84."
    )
    date_range: Tuple[str, str] = Field(
        ..., description="('YYYY-MM-DD', 'YYYY-MM-DD') season start/end."
    )
    crs: str = Field(default="EPSG:32643", description="Projected CRS of the cube.")
    resolution_m: int = Field(default=10, description="Spatial resolution in metres.")
    n_timesteps: int  = Field(..., ge=1, description="Number of time composites.")
    variables: List[str] = Field(..., min_length=1, description="Variable names in the cube.")
    cloud_masked_steps: List[int] = Field(
        default_factory=list,
        description="Time-step indices where Sentinel-2 was fully cloud-masked (SAR-only).",
    )

    # Mandatory variables (used by ML agents)
    REQUIRED_VARIABLES: List[str] = Field(
        default=[
            "B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12",
            "NDVI","NDWI","LSWI","EVI","NDRE","LAI_proxy",
            "VV","VH","VV_VH_ratio","RVI",
        ],
        exclude=True,    # not serialised — class-level constant
    )

    provenance: ProvenanceBlock

    @model_validator(mode="after")
    def check_required_variables(self) -> "ARCManifest":
        required = {
            "B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12",
            "NDVI","NDWI","LSWI","EVI","NDRE","LAI_proxy",
            "VV","VH","VV_VH_ratio","RVI",
        }
        missing = required - set(self.variables)
        if missing:
            raise ValueError(f"ARC missing required variables: {sorted(missing)}")
        return self

    @field_validator("zarr_path")
    @classmethod
    def zarr_must_exist(cls, v: str) -> str:
        if not Path(v).exists():
            raise ValueError(f"Zarr store not found at: {v}")
        return v


# ── Phase 2 gate-out: Label Set ───────────────────────────────────────────────

class FieldLabel(BaseModel):
    """A single labelled field polygon."""
    field_id:     int
    crop_class:   CropClass
    sowing_date:  str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    harvest_date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    mandal:       str
    source:       LabelSource
    confidence:   float = Field(..., ge=0.0, le=1.0)


class PhenologyEntry(BaseModel):
    """One row of the phenology calendar."""
    crop_class: CropClass
    stage:      PhenologyStage
    dap_start:  int = Field(..., ge=0)
    dap_end:    int = Field(..., ge=0)

    @model_validator(mode="after")
    def dap_order(self) -> "PhenologyEntry":
        if self.dap_end <= self.dap_start:
            raise ValueError(f"dap_end ({self.dap_end}) must be > dap_start ({self.dap_start})")
        return self


class StressEvent(BaseModel):
    """A weak stress label for one field at one date."""
    field_id:    int
    date:        str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    stress_flag: int = Field(..., ge=0, le=1)
    severity:    float = Field(..., ge=0.0, le=3.0)
    source:      LabelSource


class LabelSet(BaseModel):
    """
    Full ground-truth package produced by A2.

    Gate-out artifact for Phase 2.
    Gate-in validation for Phases 3, 4, 5.
    """
    gpkg_path:       str  = Field(..., description="Path to fields_kharif2024.gpkg")
    calendar_path:   str  = Field(..., description="Path to phenology_calendar.csv")
    stress_path:     str  = Field(..., description="Path to stress_events.csv")
    n_fields:        int  = Field(..., ge=1)
    n_stress_events: int  = Field(..., ge=0)
    fields_per_class: Dict[str, int] = Field(..., description="Count per CropClass.")
    provenance: ProvenanceBlock

    @model_validator(mode="after")
    def minimum_labels(self) -> "LabelSet":
        required_classes = ["paddy_rice", "cotton", "maize", "soybean"]
        for cls in required_classes:
            n = self.fields_per_class.get(cls, 0)
            if n < 30:
                raise ValueError(
                    f"Insufficient labels for {cls}: {n} < 30 required. "
                    "Collect more ground truth before proceeding."
                )
        return self


# ── Phase 3/4/5 gate-out: Model Card ─────────────────────────────────────────

class SpatialCVMetrics(BaseModel):
    """Per-model spatial cross-validation results."""
    n_folds:       int   = Field(..., ge=2)
    buffer_m:      float = Field(..., ge=0.0)
    metric_name:   str   = Field(..., description="Primary metric (e.g. 'macro_f1').")
    mean:          float = Field(..., ge=0.0, le=1.0)
    std:           float = Field(..., ge=0.0)
    per_class:     Dict[str, float] = Field(default_factory=dict)


class ModelCard(BaseModel):
    """
    Describes a trained ML model artifact.

    Gate-out for Phases 3, 4, 5.
    Gate-in for Phase 6 (consolidated CV report).
    """
    model_name:    str   = Field(..., description="e.g. 'DualBranchCropClassifier'")
    checkpoint_path: str = Field(..., description="Absolute path to model.pt")
    phase:         int   = Field(..., ge=3, le=5)
    mlflow_run_id: Optional[str] = None
    spatial_cv:    SpatialCVMetrics
    training_config: Dict[str, Any] = Field(default_factory=dict)
    provenance:    ProvenanceBlock

    @field_validator("checkpoint_path")
    @classmethod
    def checkpoint_must_exist(cls, v: str) -> str:
        if not Path(v).exists():
            raise ValueError(f"Model checkpoint not found: {v}")
        return v


# ── Phase 6 gate-out: Consolidated CV Report ──────────────────────────────────

class SpatialCVReport(BaseModel):
    """
    Consolidated spatial CV report for all three models.

    Gate-out for Phase 6.  Gate-in for Phase 8 (API).
    Four invariants validated at construction time.
    """
    aoi:            str
    season:         str
    n_folds:        int
    buffer_m:       float
    total_fields:   int
    generated_at:   str

    # Per-model results
    crop_classifier: Dict[str, Any]
    phenology:       Dict[str, Any]
    stress_detector: Dict[str, Any]

    provenance: ProvenanceBlock

    @model_validator(mode="after")
    def enforce_invariants(self) -> "SpatialCVReport":
        """CLAUDE.md hard rules — all must pass or Phase 6 DoD is NOT met."""
        errors = []

        # Invariant 1: Crop macro-F1 > 0.75
        f1 = self.crop_classifier.get("macro_f1_mean", 0.0)
        if f1 < 0.75:
            errors.append(f"[INV-1] Crop macro-F1 {f1:.3f} < 0.75 target.")

        # Invariant 2: Zero backward transitions
        bt = self.phenology.get("backward_transitions_total", 999)
        if bt != 0:
            errors.append(f"[INV-2] {bt} backward phenology transitions detected. CRF constraint violated.")

        # Invariant 3: Maturation FPR < 5%
        fpr = self.stress_detector.get("false_positive_rate_maturation", 1.0)
        if fpr >= 0.05:
            errors.append(f"[INV-3] Maturation FPR {fpr:.3f} ≥ 0.05. Senescence misclassified as stress.")

        # Invariant 4: MLP beats rule-only
        rule_f1 = self.stress_detector.get("rule_only_f1", 0.0)
        mlp_f1  = self.stress_detector.get("rule_plus_mlp_f1", 0.0)
        if mlp_f1 <= rule_f1:
            errors.append(
                f"[INV-4] Rule+MLP F1 {mlp_f1:.3f} ≤ rule-only F1 {rule_f1:.3f}. "
                "MLP not adding value — retrain stress detector."
            )

        if errors:
            raise ValueError(
                "Phase 6 DoD NOT met. Fix these issues before proceeding to Phase 8:\n"
                + "\n".join(f"  • {e}" for e in errors)
            )
        return self


# ── Phase 7 gate-out: Advisory Record ────────────────────────────────────────

class IrrigationAdvice(BaseModel):
    """
    Single field irrigation prescription.
    Mirrors fasal_netra.advisory.fao56_advisor.IrrigationPrescription but
    is the canonical wire-format for the API and frontend.
    """
    field_id:             int
    decision_date:        str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    crop_class:           CropClass
    irrigate:             bool
    depth_mm:             float = Field(..., ge=0.0)
    volume_liters_ha:     float = Field(..., ge=0.0)
    days_until_critical:  int   = Field(..., ge=0)
    current_depletion_mm: float = Field(..., ge=0.0)
    raw_mm:               float = Field(..., ge=0.0)
    taw_mm:               float = Field(..., ge=0.0)
    stress_flag:          bool
    stage:                PhenologyStage
    stress_level:         StressLevel
    ks:                   float = Field(..., ge=0.0, le=1.0)
    confidence:           float = Field(..., ge=0.0, le=1.0)
    reasoning:            str
    provenance:           ProvenanceBlock

    @model_validator(mode="after")
    def confidence_consistency(self) -> "IrrigationAdvice":
        # When physics + ML agree on irrigation, confidence must be ≥ 0.90
        if self.irrigate and self.stress_flag and self.confidence < 0.90:
            raise ValueError(
                f"Physics+ML agree (irrigate=True, stress_flag=True) but confidence={self.confidence} < 0.90. "
                "This indicates a calculation error in FAO56IrrigationAdvisor.advise()."
            )
        return self


class AdvisoryRecord(BaseModel):
    """
    Full advisory run for one AOI × date.

    Gate-out artifact for Phase 7.
    Gate-in for Phase 8 (API pre-population).
    """
    aoi_name:      str
    run_date:      str   = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$")
    n_fields:      int   = Field(..., ge=1)
    prescriptions: List[IrrigationAdvice] = Field(..., min_length=1)
    provenance:    ProvenanceBlock

    @model_validator(mode="after")
    def at_least_one_irrigate(self) -> "AdvisoryRecord":
        if not any(p.irrigate for p in self.prescriptions):
            raise ValueError(
                "No field received irrigate=True in this advisory run. "
                "Check FAO-56 SWB inputs — depletion may not be reaching RAW."
            )
        return self


# ── Phase 7 sub-type: per-field time-series ───────────────────────────────────

class FieldPrediction(BaseModel):
    """
    Complete per-field inference output across the season.
    Used by the API to serve /stress-history and /phenology endpoints.
    """
    field_id:       int
    crop_class:     CropClass
    mandal:         str
    dates:          List[str]           # ISO date per time step
    stages:         List[PhenologyStage]
    stage_indices:  List[int]
    transitions:    List[int]           # 0 = stay, 1 = advance
    lswi_z:         List[float]
    ndwi_z:         List[float]
    stress_flags:   List[bool]
    stress_probs:   List[float]
    severity:       List[float]
    crop_probs:     List[float]         # softmax probability for predicted class
    gate_values:    List[float]         # AEF fusion gate (cloud robustness)
    provenance:     ProvenanceBlock

    @model_validator(mode="after")
    def consistent_lengths(self) -> "FieldPrediction":
        T = len(self.dates)
        for field_name in ("stages", "stage_indices", "lswi_z", "ndwi_z",
                           "stress_flags", "stress_probs", "severity",
                           "crop_probs", "gate_values"):
            val = getattr(self, field_name)
            if len(val) != T:
                raise ValueError(
                    f"FieldPrediction.{field_name} has length {len(val)}, expected {T} (= len(dates))."
                )
        if len(self.transitions) != T - 1:
            raise ValueError(
                f"FieldPrediction.transitions has length {len(self.transitions)}, expected {T-1}."
            )
        return self

    @model_validator(mode="after")
    def monotonic_stages(self) -> "FieldPrediction":
        for i in range(1, len(self.stage_indices)):
            if self.stage_indices[i] < self.stage_indices[i - 1]:
                raise ValueError(
                    f"FieldPrediction for field {self.field_id}: backward stage transition at "
                    f"step {i} ({self.stages[i-1]} → {self.stages[i]}). CRF constraint violated."
                )
        return self
