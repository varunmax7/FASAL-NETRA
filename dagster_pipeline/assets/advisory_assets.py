"""
Dagster software-defined assets for the FASAL-NETRA advisory pipeline.

Asset graph
───────────
  demo_parcels
      └─► advisory_record
              └─► advisory_geojson
              └─► advisory_sample_json
              └─► fao56_log

In production these consume ARC Zarr + field labels from Phase 1/2.
In demo mode they use synthetic weather + stress signals via build_demo_parcels().
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import dagster as dg
    _DAGSTER = True
except ImportError:
    _DAGSTER = False


if _DAGSTER:
    from dagster import asset, AssetIn, Output, MetadataValue

    from config.settings import OUTPUTS_DIR
    from fasal_netra.pipeline.run_advisory import build_demo_parcels
    from fasal_netra.advisory.advisory_runner import AdvisoryRunner

    @asset(
        description="Synthetic demo parcels for Nizamabad Kharif 2024 advisory run.",
        group_name="phase7_advisory",
    )
    def demo_parcels(context) -> list:
        n      = context.op_config.get("n_fields", 8) if context.op_config else 8
        date_  = context.op_config.get("decision_date", "2024-08-15") if context.op_config else "2024-08-15"
        parcels = build_demo_parcels(n=n, decision_date=date_)
        context.log.info(f"Built {len(parcels)} demo parcels for {date_}")
        return parcels   # list[ParcelInput] — serialised via pickle

    @asset(
        ins={"parcels": AssetIn("demo_parcels")},
        description="FAO-56 advisory run — produces AdvisoryRecord + GeoJSON + CSV.",
        group_name="phase7_advisory",
    )
    def advisory_record(context, parcels: list) -> dict:
        date_ = context.op_config.get("decision_date", "2024-08-15") if context.op_config else "2024-08-15"
        runner = AdvisoryRunner(
            aoi_name      = "nizamabad_kharif2024",
            season        = "kharif2024",
            decision_date = date_,
            output_dir    = OUTPUTS_DIR / "advisory",
        )
        record = runner.run(parcels)
        n_irr  = sum(1 for p in record.prescriptions if p.irrigate)
        context.log.info(f"Advisory run done — {n_irr}/{record.n_fields} irrigate=True")

        return {
            "aoi_name":    record.aoi_name,
            "run_date":    record.run_date,
            "n_fields":    record.n_fields,
            "n_irrigate":  n_irr,
            "prescriptions": [p.model_dump() for p in record.prescriptions],
        }

    @asset(
        ins={"record": AssetIn("advisory_record")},
        description="advisory_sample.json gate artifact for Phase 7 DoD.",
        group_name="phase7_advisory",
    )
    def advisory_sample_json(context, record: dict) -> Output[Path]:
        out = OUTPUTS_DIR / "advisory_sample.json"
        out.write_text(json.dumps(record["prescriptions"], indent=2, default=str))
        context.log.info(f"Wrote {out}")
        return Output(
            value=out,
            metadata={"path": MetadataValue.path(str(out)), "n_fields": record["n_fields"]},
        )

else:
    # Dagster not installed — expose no-op stubs so the module is importable
    def demo_parcels(*a, **kw):    # type: ignore[misc]
        raise ImportError("dagster is not installed. Install it to use Dagster assets.")

    def advisory_record(*a, **kw): # type: ignore[misc]
        raise ImportError("dagster is not installed.")

    def advisory_sample_json(*a, **kw): # type: ignore[misc]
        raise ImportError("dagster is not installed.")
