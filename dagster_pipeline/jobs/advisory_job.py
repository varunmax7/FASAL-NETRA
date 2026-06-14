"""
Dagster job definition for the full FASAL-NETRA advisory pipeline.

Usage (production):
  dagster job execute -m dagster_pipeline -j fasal_netra_advisory_job \\
      --config '{"ops": {"demo_parcels": {"config": {"n_fields": 50, "decision_date": "2024-08-15"}}}}'

The job runs:
  demo_parcels → advisory_record → advisory_sample_json
"""
from __future__ import annotations

try:
    import dagster as dg
    from dagster_pipeline.assets.advisory_assets import (
        advisory_record,
        advisory_sample_json,
        demo_parcels,
    )

    fasal_netra_advisory_job = dg.define_asset_job(
        name       = "fasal_netra_advisory_job",
        selection  = [demo_parcels, advisory_record, advisory_sample_json],
        description= (
            "Full FASAL-NETRA advisory pipeline: "
            "synthetic parcels → FAO-56 SWB → AdvisoryRecord → gate artifact."
        ),
    )

    # Dagster Definitions object (needed for `dagster dev`)
    defs = dg.Definitions(
        assets = [demo_parcels, advisory_record, advisory_sample_json],
        jobs   = [fasal_netra_advisory_job],
    )

except ImportError:
    fasal_netra_advisory_job = None  # type: ignore[assignment]
    defs = None                      # type: ignore[assignment]
