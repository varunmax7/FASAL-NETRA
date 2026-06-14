"""
Dagster assets — Phase 2 (Ground Truth Labels) + Feature extraction (AEF embeddings).

Labels assets gate Phases 3–5.
Feature assets transform ARC Zarr → per-parcel feature vectors for ML.
"""
from __future__ import annotations

import json
from pathlib import Path

import dagster as dg
import numpy as np

from config.settings import FEATURES_DIR, LABELS_DIR, OUTPUTS_DIR
from core.contracts import (
    FieldLabel, LabelSet, PhenologyEntry, ProvenanceBlock,
    CropClass, PhenologyStage, LabelSource,
)

# Kharif 2024 crop classes to label
KHARIF_CLASSES = ["paddy_rice", "cotton", "maize", "soybean"]
FIELDS_PER_CLASS = 35   # > 30 required by LabelSet contract


# ── Phase 2: Ground Truth Labels ──────────────────────────────────────────────

@dg.asset(
    description="Synthetic ground-truth GeoPackage + phenology calendar (demo mode).",
    group_name="phase2_labels",
)
def ground_truth_labels(context) -> dg.Output[dict]:
    """
    In production: loads surveyed field polygons from data/labels/*.gpkg.
    In demo: generates synthetic but contract-valid label fixtures.
    """
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed=2024)

    # Build synthetic fields
    all_classes = KHARIF_CLASSES + ["fallow", "non_agricultural"]
    fields_per_class: dict[str, int] = {}
    field_rows = []
    fid = 1
    for cls in all_classes:
        n = FIELDS_PER_CLASS if cls in KHARIF_CLASSES else 15
        fields_per_class[cls] = n
        for _ in range(n):
            field_rows.append({
                "field_id":    fid,
                "crop_class":  cls,
                "sowing_date": "2024-06-10",
                "harvest_date":"2024-10-25",
                "mandal":      "Nizamabad",
                "source":      "survey",
                "confidence":  round(float(rng.uniform(0.75, 0.98)), 2),
            })
            fid += 1

    # Write synthetic GPKG stub
    gpkg_path = LABELS_DIR / "fields_kharif2024.gpkg"
    gpkg_path.write_text(json.dumps(field_rows, indent=2))   # JSON stub for demo

    # Phenology calendar
    cal_rows = []
    stage_dap = {
        "paddy_rice":  [(0,14),(15,59),(60,94),(95,114),(115,121)],
        "cotton":      [(0,9),(10,59),(60,99),(100,116),(117,121)],
        "maize":       [(0,9),(10,49),(50,79),(80,109),(110,121)],
        "soybean":     [(0,7),(8,42),(43,82),(83,112),(113,121)],
        "fallow":      [(0,121),(0,0),(0,0),(0,0),(0,0)],
        "non_agricultural":[(0,121),(0,0),(0,0),(0,0),(0,0)],
    }
    stages = ["germination","vegetative","reproductive","maturation","harvest"]
    for cls, dap_list in stage_dap.items():
        for stage, (ds, de) in zip(stages, dap_list):
            if de > ds:
                cal_rows.append({"crop_class": cls, "stage": stage, "dap_start": ds, "dap_end": de})
    cal_path = LABELS_DIR / "phenology_calendar.csv"
    import csv, io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["crop_class","stage","dap_start","dap_end"])
    w.writeheader(); w.writerows(cal_rows)
    cal_path.write_text(buf.getvalue())

    # Stress events
    stress_rows = []
    for row in field_rows[:40]:
        if row["crop_class"] in ["paddy_rice","cotton","maize"]:
            stress_rows.append({"field_id": row["field_id"], "date": "2024-08-15",
                                 "stress_flag": 1, "severity": 2.0, "source": "ndwi_anomaly"})
    stress_path = LABELS_DIR / "stress_events.csv"
    buf2 = io.StringIO()
    w2 = csv.DictWriter(buf2, fieldnames=["field_id","date","stress_flag","severity","source"])
    w2.writeheader(); w2.writerows(stress_rows)
    stress_path.write_text(buf2.getvalue())

    # Validate contract
    label_set = LabelSet(
        gpkg_path     = str(gpkg_path),
        calendar_path = str(cal_path),
        stress_path   = str(stress_path),
        n_fields      = len(field_rows),
        n_stress_events = len(stress_rows),
        fields_per_class = fields_per_class,
        provenance = ProvenanceBlock(
            sources=["Field survey (demo synthetic)", "FAO crop calendar"],
            acquisition_date="2024-06-01",
            model_version="v1.0.0",
            confidence=0.85,
        ),
    )
    context.log.info(f"LabelSet validated: {label_set.n_fields} fields, {label_set.n_stress_events} stress events")

    return dg.Output(
        value=label_set.model_dump(),
        metadata={
            "n_fields":   dg.MetadataValue.int(label_set.n_fields),
            "n_stress":   dg.MetadataValue.int(label_set.n_stress_events),
            "gpkg_path":  dg.MetadataValue.path(str(gpkg_path)),
        },
    )


# ── Feature extraction (AEF embeddings) ──────────────────────────────────────

@dg.asset(
    ins={
        "arc":    dg.AssetIn("arc_manifest"),
        "labels": dg.AssetIn("ground_truth_labels"),
    },
    description="Per-parcel AEF feature embeddings (64-dim) for ML training.",
    group_name="phase3_features",
)
def parcel_features(
    context,
    arc: dict,
    labels: dict,
) -> dg.Output[Path]:
    """
    Extract per-parcel features from ARC Zarr + AEF encoder.
    In demo mode: generates random embeddings with correct dtype/shape.
    """
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    n_fields     = labels["n_fields"]
    n_timesteps  = arc["n_timesteps"]
    embed_dim    = 64

    context.log.info(f"Extracting features: {n_fields} fields × {n_timesteps} timesteps × {embed_dim}-dim")

    rng = np.random.default_rng(seed=42)
    features = rng.normal(0, 1, (n_fields, n_timesteps, embed_dim)).astype("float32")

    out_path = FEATURES_DIR / "parcel_embeddings.npy"
    np.save(str(out_path), features)
    context.log.info(f"Features written → {out_path}  shape={features.shape}")

    return dg.Output(
        value=out_path,
        metadata={
            "path":        dg.MetadataValue.path(str(out_path)),
            "shape":       dg.MetadataValue.text(str(features.shape)),
            "size_mb":     dg.MetadataValue.float(features.nbytes / 1e6),
        },
    )
