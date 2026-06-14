"""
FASAL-NETRA Dagster Definitions.

Asset dependency graph (mirrors CLAUDE.md §2 system diagram):

  arc_zarr_store ──► arc_manifest
                          │
  ground_truth_labels ────┤
                          │
                   parcel_features
                    ├──► crop_classifier ──────────────────────────────┐
                    └──► phenology_estimator ──────────────────────────┤
                                                                        │
                                         stress_detector ◄────────────┘
                                               │
                                        spatial_cv_report
                                               │
                             demo_parcels ─► advisory_record ─► advisory_sample_json
                                               │
                                           cog_tiles
                                               │
              ┌───────────────────────────────┘
              │
    validation_spatial_cv
    validation_fusion_ablation
    validation_stress_leadtime
    validation_parcel_walkthrough

`dagster materialize` runs the full DAG from raw data to validated output.
"""
from __future__ import annotations

import dagster as dg

from dagster_pipeline.assets.arc_assets import arc_manifest, arc_zarr_store
from dagster_pipeline.assets.advisory_assets import (
    advisory_record, advisory_sample_json, demo_parcels,
)
from dagster_pipeline.assets.feature_assets import ground_truth_labels, parcel_features
from dagster_pipeline.assets.model_assets import (
    crop_classifier, phenology_estimator, spatial_cv_report, stress_detector,
)
from dagster_pipeline.assets.tile_assets import cog_tiles
from dagster_pipeline.assets.validation_assets import (
    validation_fusion_ablation,
    validation_parcel_walkthrough,
    validation_spatial_cv,
    validation_stress_leadtime,
)

ALL_ASSETS = [
    # Phase 1 — ARC
    arc_zarr_store,
    arc_manifest,
    # Phase 2 — Labels + Features
    ground_truth_labels,
    parcel_features,
    # Phase 3–5 — Models
    crop_classifier,
    phenology_estimator,
    stress_detector,
    # Phase 6 — Spatial CV
    spatial_cv_report,
    # Phase 7 — Advisory
    demo_parcels,
    advisory_record,
    advisory_sample_json,
    # Phase 8 — Tiles
    cog_tiles,
    # Validation pack
    validation_spatial_cv,
    validation_fusion_ablation,
    validation_stress_leadtime,
    validation_parcel_walkthrough,
]

# ── Jobs ──────────────────────────────────────────────────────────────────────

full_pipeline_job = dg.define_asset_job(
    name       = "fasal_netra_full_pipeline",
    selection  = ALL_ASSETS,
    description= (
        "Full FASAL-NETRA pipeline: ARC → features → models → advisory → tiles → validation. "
        "Run with: dagster job execute -m dagster_pipeline -j fasal_netra_full_pipeline"
    ),
    tags={"aoi": "nizamabad_kharif2024", "season": "kharif2024"},
)

advisory_only_job = dg.define_asset_job(
    name      = "fasal_netra_advisory_job",
    selection = [demo_parcels, advisory_record, advisory_sample_json],
    description="Run advisory engine only (skips model training).",
)

validation_job = dg.define_asset_job(
    name      = "fasal_netra_validation_job",
    selection = [
        arc_manifest, ground_truth_labels, parcel_features,
        crop_classifier, phenology_estimator, stress_detector, spatial_cv_report,
        demo_parcels, advisory_record,
        validation_spatial_cv, validation_fusion_ablation,
        validation_stress_leadtime, validation_parcel_walkthrough,
    ],
    description="Build models + produce full validation pack for judges.",
)

# ── Schedules ─────────────────────────────────────────────────────────────────

daily_advisory_schedule = dg.ScheduleDefinition(
    job        = advisory_only_job,
    cron_schedule = "0 5 * * *",   # 05:00 UTC daily during Kharif season
    name       = "daily_advisory",
    description= "Daily 05:00 UTC irrigation advisory run for Nizamabad mandal.",
)

# ── Definitions ───────────────────────────────────────────────────────────────

defs = dg.Definitions(
    assets    = ALL_ASSETS,
    jobs      = [full_pipeline_job, advisory_only_job, validation_job],
    schedules = [daily_advisory_schedule],
)
