"""
Seed the database with synthetic demo data (used in dev and tests).
Reads advisory_sample.json to populate advisory_prescriptions.
"""
from __future__ import annotations

import json
import uuid
from datetime import date, timedelta
from pathlib import Path
from typing import List

from sqlalchemy.ext.asyncio import AsyncSession

from api.db.models import AdvisoryPrescriptionRow, Field, FieldPredictionRow
from config.settings import OUTPUTS_DIR, PHENOLOGY_STAGES


ADVISORY_SAMPLE = OUTPUTS_DIR / "advisory_sample.json"


async def seed_fields(db: AsyncSession, n: int = 5) -> List[int]:
    """Insert n synthetic field records; return their field_ids."""
    crop_cycle = ["paddy_rice", "cotton", "maize", "soybean", "fallow"]
    field_ids: List[int] = []
    for i in range(1, n + 1):
        crop = crop_cycle[(i - 1) % len(crop_cycle)]
        row = Field(
            field_id    = i,
            geom        = None,
            crop_class  = crop,
            sowing_date = date(2024, 6, 15),
            harvest_date= date(2024, 10, 31),
            mandal      = "Nizamabad",
            source      = "survey",
            confidence  = 0.90,
        )
        db.add(row)
        field_ids.append(i)
    await db.commit()
    return field_ids


async def seed_predictions(db: AsyncSession, field_ids: List[int]) -> None:
    """Insert synthetic per-time-step predictions for each field."""
    stages_cycle = PHENOLOGY_STAGES
    start = date(2024, 6, 1)
    for fid in field_ids:
        for t in range(15):
            comp_date = start + timedelta(days=t * 10)
            stage_idx = min(t * 15 // 122, len(stages_cycle) - 1)
            row = FieldPredictionRow(
                field_id       = fid,
                composite_date = comp_date,
                stage          = stages_cycle[stage_idx],
                stage_index    = stage_idx,
                lswi_z         = round(-0.5 + t * 0.05, 2),
                ndwi_z         = round(-0.3 + t * 0.03, 2),
                stress_flag    = (t % 4 == 0),
                stress_prob    = round(0.2 + (t % 4) * 0.2, 2),
                severity       = round((t % 4) * 0.8, 2),
                crop_prob      = 0.85,
                gate_value     = 0.72,
                model_version  = "v1.0.0",
            )
            db.add(row)
    await db.commit()


async def seed_advisories(db: AsyncSession, field_ids: List[int]) -> None:
    """Populate advisory_prescriptions from advisory_sample.json (if present)."""
    if ADVISORY_SAMPLE.exists():
        prescriptions = json.loads(ADVISORY_SAMPLE.read_text())
    else:
        prescriptions = []

    decision_date = date(2024, 8, 15)

    for fid in field_ids:
        # Find matching prescription or synthesise a stub
        presc = next((p for p in prescriptions if p["field_id"] == fid), None)
        if presc:
            provenance = presc.get("provenance", {})
            row = AdvisoryPrescriptionRow(
                field_id             = fid,
                decision_date        = date.fromisoformat(presc["decision_date"]),
                irrigate             = presc["irrigate"],
                depth_mm             = presc["depth_mm"],
                volume_liters_ha     = presc["volume_liters_ha"],
                days_until_critical  = presc["days_until_critical"],
                current_depletion_mm = presc["current_depletion_mm"],
                raw_mm               = presc["raw_mm"],
                taw_mm               = presc["taw_mm"],
                stress_flag          = presc["stress_flag"],
                stage                = presc["stage"],
                ks                   = presc["ks"],
                confidence           = presc["confidence"],
                reasoning            = presc["reasoning"],
                provenance           = provenance,
            )
        else:
            row = AdvisoryPrescriptionRow(
                field_id             = fid,
                decision_date        = decision_date,
                irrigate             = False,
                depth_mm             = 0.0,
                volume_liters_ha     = 0.0,
                days_until_critical  = 999,
                current_depletion_mm = 10.0,
                raw_mm               = 47.5,
                taw_mm               = 95.0,
                stress_flag          = False,
                stage                = "vegetative",
                ks                   = 0.99,
                confidence           = 0.85,
                reasoning            = "Soil water above RAW.",
                provenance           = {
                    "sources": ["FAO-56 SWB"],
                    "acquisition_date": "2024-08-15",
                    "model_version": "v1.0.0",
                    "confidence": 0.85,
                    "generated_at": "2024-08-15T00:00:00Z",
                },
            )
        db.add(row)
    await db.commit()


async def run_seed(db: AsyncSession, n_fields: int = 5) -> None:
    field_ids = await seed_fields(db, n_fields)
    await seed_predictions(db, field_ids)
    await seed_advisories(db, field_ids)
