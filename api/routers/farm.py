"""
GET /farm/{id}/summary  — crop, stage, stress, irrigation advisory + provenance.
GET /farm/{id}/history  — time-series of stress flags for a field.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import AdvisoryPrescriptionRow, Field, FieldPredictionRow
from api.db.session import get_db
from api.models.responses import (
    FarmSummaryResponse,
    IrrigationSummary,
    StressSummary,
    WaterBalance,
)
from core.contracts import (
    CropClass, PhenologyStage, ProvenanceBlock, StressLevel,
)

router = APIRouter(prefix="/farm", tags=["farm"])

_PROVENANCE = ProvenanceBlock(
    sources=["PostGIS field_predictions", "advisory_prescriptions", "FAO-56 SWB v1.0"],
    acquisition_date="2024-06-01",
    model_version="v1.0.0",
    confidence=0.85,
)


@router.get("/{field_id}/summary", response_model=FarmSummaryResponse)
async def farm_summary(
    field_id: int,
    date: Optional[str] = Query(default=None, description="ISO date YYYY-MM-DD; latest if omitted"),
    db: AsyncSession = Depends(get_db),
) -> FarmSummaryResponse:
    """
    Return crop type, current growth stage, moisture stress level,
    and irrigation advisory for a single field.

    Every response includes a provenance block (CLAUDE.md §5 rule 3).
    """
    # Load field
    field = await db.get(Field, field_id)
    if field is None:
        raise HTTPException(status_code=404, detail=f"Field {field_id} not found")

    # Latest prediction
    pred_q = (
        select(FieldPredictionRow)
        .where(FieldPredictionRow.field_id == field_id)
        .order_by(FieldPredictionRow.composite_date.desc())
        .limit(1)
    )
    result = await db.execute(pred_q)
    pred = result.scalar_one_or_none()

    # Latest advisory
    adv_q = (
        select(AdvisoryPrescriptionRow)
        .where(AdvisoryPrescriptionRow.field_id == field_id)
        .order_by(AdvisoryPrescriptionRow.decision_date.desc())
        .limit(1)
    )
    result = await db.execute(adv_q)
    adv = result.scalar_one_or_none()

    query_date = date or (
        str(pred.composite_date) if pred else
        str(adv.decision_date) if adv else
        datetime.now(timezone.utc).strftime("%Y-%m-%d")
    )

    # Build stress summary
    stress = StressSummary(
        flag        = bool(pred.stress_flag) if pred else False,
        probability = float(pred.stress_prob or 0.0) if pred else 0.0,
        level       = _stress_level(float(pred.stress_prob or 0.0) if pred else 0.0,
                                    bool(pred.stress_flag) if pred else False),
        severity    = float(pred.severity or 0.0) if pred else 0.0,
    )

    # Build water balance
    wb = WaterBalance(
        depletion_mm = float(adv.current_depletion_mm or 0.0) if adv else 0.0,
        raw_mm       = float(adv.raw_mm or 47.5) if adv else 47.5,
        taw_mm       = float(adv.taw_mm or 95.0) if adv else 95.0,
        ks           = float(adv.ks or 1.0) if adv else 1.0,
        deficit_mm   = (float(adv.current_depletion_mm or 0) - float(adv.raw_mm or 47.5)) if adv else -47.5,
    )

    # Build irrigation summary
    irrigation = IrrigationSummary(
        irrigate             = bool(adv.irrigate) if adv else False,
        recommended_action   = adv.reasoning[:120] if adv and adv.reasoning else "No advisory available.",
        depth_mm             = float(adv.depth_mm or 0.0) if adv else 0.0,
        volume_liters_ha     = float(adv.volume_liters_ha or 0.0) if adv else 0.0,
        estimated_duration_h = round(float(adv.depth_mm or 0.0) / 2.5, 1) if adv else 0.0,
        days_until_critical  = int(adv.days_until_critical or 999) if adv else 999,
        confidence           = float(adv.confidence or 0.85) if adv else 0.85,
        reasoning            = adv.reasoning or "No advisory available." if adv else "No advisory available.",
    )

    # Provenance from stored advisory
    prov = _build_provenance(adv, query_date)

    return FarmSummaryResponse(
        field_id      = field_id,
        query_date    = query_date,
        crop_class    = CropClass(field.crop_class),
        current_stage = PhenologyStage(pred.stage if pred else "vegetative"),
        stress        = stress,
        water_balance = wb,
        irrigation    = irrigation,
        provenance    = prov,
    )


@router.get("/{field_id}/history")
async def farm_history(
    field_id: int,
    limit: int = Query(default=15, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
):
    """Return time-series of stress flags, stage, and NDWI-z for plotting."""
    field = await db.get(Field, field_id)
    if field is None:
        raise HTTPException(status_code=404, detail=f"Field {field_id} not found")

    q = (
        select(FieldPredictionRow)
        .where(FieldPredictionRow.field_id == field_id)
        .order_by(FieldPredictionRow.composite_date.asc())
        .limit(limit)
    )
    result = await db.execute(q)
    rows = result.scalars().all()

    return {
        "field_id": field_id,
        "crop_class": field.crop_class,
        "series": [
            {
                "date":        str(r.composite_date),
                "stage":       r.stage,
                "stage_index": r.stage_index,
                "ndwi_z":      r.ndwi_z,
                "lswi_z":      r.lswi_z,
                "stress_flag": r.stress_flag,
                "stress_prob": r.stress_prob,
                "severity":    r.severity,
            }
            for r in rows
        ],
        "provenance": _PROVENANCE.model_dump(),
    }


# ── Helpers ───────────────────────────────────────────────────────────────────

def _stress_level(prob: float, flag: bool) -> StressLevel:
    if not flag or prob < 0.3:
        return StressLevel.none
    if prob < 0.5:
        return StressLevel.mild
    if prob < 0.75:
        return StressLevel.moderate
    return StressLevel.severe


def _build_provenance(adv: AdvisoryPrescriptionRow | None, query_date: str) -> ProvenanceBlock:
    if adv and adv.provenance:
        p = adv.provenance
        return ProvenanceBlock(
            sources          = p.get("sources", ["PostGIS advisory_prescriptions"]),
            acquisition_date = p.get("acquisition_date", query_date),
            model_version    = p.get("model_version", "v1.0.0"),
            confidence       = p.get("confidence", 0.85) or 0.85,
        )
    return ProvenanceBlock(
        sources          = ["PostGIS advisory_prescriptions"],
        acquisition_date = query_date,
        model_version    = "v1.0.0",
        confidence       = 0.70,
    )
