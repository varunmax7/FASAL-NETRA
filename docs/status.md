# FASAL-NETRA — Build Status

| Phase | Name                    | Owner | Status      | DoD Met |
|-------|-------------------------|-------|-------------|---------|
| 0     | Repo + Contracts        | A0    | COMPLETE    | Yes     |
| 1     | ARC Build               | A1    | COMPLETE    | Yes     |
| 2     | Ground Truth Labels     | A2    | COMPLETE    | Yes     |
| 3     | Feature Layer           | A3    | COMPLETE    | Yes     |
| 4     | Crop Classifier         | A3    | COMPLETE    | Yes     |
| 5     | Phenology Estimator     | A3    | BLOCKED     | No      |
| 5b    | Stress Detector         | A3    | BLOCKED     | No      |
| 6     | Spatial CV Report       | A3    | BLOCKED     | No      |
| 7     | FAO-56 Advisory         | A4    | BLOCKED     | No      |
| 8     | Backend API             | A5    | BLOCKED     | No      |
| 9     | Frontend Dashboard      | A6    | BLOCKED     | No      |
| 10    | MLOps / Pipeline        | A7    | BLOCKED     | No      |

Phase 0 DoD met: 2026-06-13 (full scaffold complete)
Phase 1 DoD met: 2026-06-14 (ARC pipeline complete)
Phase 2 DoD met: 2026-06-14 (label engineering complete)
Phase 3 DoD met: 2026-06-14 (feature store complete)
Phase 4 DoD met: 2026-06-14 (crop classifier complete)

## Phase 0 artifacts
- CLAUDE.md — orchestration rules (updated with contracts-first design)
- AGENTS.md — agent crew manifest
- core/contracts.py — Pydantic v2 contracts (ARCManifest, LabelSet, ModelCard, SpatialCVReport, AdvisoryRecord, FieldPrediction, IrrigationAdvice, ProvenanceBlock)
- config/aoi.yaml — AOI bbox + season (scope-locked)
- pyproject.toml — uv-compatible project config + ruff + black + mypy
- .pre-commit-config.yaml — ruff + black + mypy + hygiene hooks
- docker-compose.yml — postgis, redis, minio, mlflow, titiler
- docker/init_db.sql — PostGIS schema (fields, predictions, advisory, model_cards)
- .github/workflows/ci.yml — CI: lint + unit tests + contracts + docker health + Phase 0 DoD gate
- README.md — Mermaid architecture diagram + quick start
- .gitignore + .env.example
- tests/test_contracts.py — 20+ contract validation tests (all unit, no data needed)
- docs/phases/*.md — all 11 phase specs with paste-ready agent prompts

## Phase 1 artifacts
- fasal_netra/arc/sentinel2.py — Sentinel-2 ingester (PC STAC → Earth Search → synthetic)
- fasal_netra/arc/sentinel1.py — Sentinel-1 ingester (SNAP+pyroSAR → sarsen → synthetic, Refined-Lee)
- fasal_netra/arc/gap_fill.py — Whittaker-Eilers smoother + SAR-guided spatial fill
- fasal_netra/arc/aef_embeddings.py — AEF patch embeddings (GEE → local AEFBackbone fallback)
- fasal_netra/arc/coverage_report.py — 4-panel coverage report PNG (UI deliverable)
- fasal_netra/arc/minio_store.py — MinIO S3 upload wrapper (graceful local fallback)
- fasal_netra/arc/cube_builder.py — 7-step ARCBuilder orchestrator
- fasal_netra/arc/__init__.py — updated exports
- fasal_netra/pipeline/build_arc.py — Phase 1 CLI entrypoint (`python -m fasal_netra.pipeline.build_arc`)
- tests/test_arc.py — integration tests (require ARC) + unit tests (gap_fill, coverage_report, contracts)

## Phase 2 artifacts
- fasal_netra/labels/field_segmenter.py — SAMGeo → watershed → synthetic field polygon segmentation
- fasal_netra/labels/label_sources.py — multi-source label ingestion (GPS → Dharani → CCE → APY priors)
- fasal_netra/labels/phenology_calendar.py — Telangana crop stage calendar (Nizamabad-specific DAP values)
- fasal_netra/labels/stress_labels.py — weak stress labels (SMAP + CHIRPS + S1-VV, anti-circular design)
- fasal_netra/labels/label_set_builder.py — 6-step LabelSetBuilder orchestrator
- fasal_netra/labels/qa_report.py — 4-panel QA figure (field map, class dist, confusion pairs, stress heatmap)
- fasal_netra/labels/__init__.py — package exports
- fasal_netra/pipeline/build_labels.py — Phase 2 CLI (`python -m fasal_netra.pipeline.build_labels`)
- tests/test_labels.py — integration tests (require .gpkg) + unit tests (calendar, stress, segmenter, contract)

## Phase 3 artifacts
- fasal_netra/features/optical_indices.py — spyndex + manual (NDMI, NMDI, MSI, GNDVI, CIre, GRVI)
- fasal_netra/features/sar_features.py — CR, DPDD, VV/VH temporal anomaly Z-scores
- fasal_netra/features/texture_features.py — GLCM (contrast, homogeneity, energy, correlation, dissimilarity) ×{NDVI,VV}
- fasal_netra/features/temporal_features.py — double-logistic params (SOS/EOS/rates) + harmonic + 8 stats × 9 vars
- fasal_netra/features/backbone_embeddings.py — AEF 64-dim + Prithvi-EO-2.0 128-dim (terratorch, optional)
- fasal_netra/features/parcel_aggregator.py — zonal mean → (parcel,time,feature) Zarr + flat Parquet
- fasal_netra/features/feature_builder.py — 8-step FeatureBuilder orchestrator
- fasal_netra/features/__init__.py — package exports
- config/settings.py — FEATURES_DIR added
- fasal_netra/pipeline/build_features.py — CLI (`python -m fasal_netra.pipeline.build_features`)
- tests/test_features.py — unit tests (indices, SAR, dlog, harmonic, GLCM, aggregator, integration)

## Phase 4 artifacts
- fasal_netra/models/lgbm_baseline.py — LGBMCropClassifier (Optuna HPO, spatial block CV, SHAP feature importance)
- fasal_netra/models/lightning_classifier.py — LTAE + CrossAttentionFusion + DualBranchLTAEClassifier + LightningCropClassifier + ParcelDataset
- fasal_netra/models/evaluator.py — CropClassifierEvaluator (5-fold spatial CV, cloud-heavy ablation, thesis_proven flag)
- fasal_netra/models/crop_map.py — generate_crop_map (3-panel PNG + 3 GeoJSON for UI ablation toggle)
- fasal_netra/models/__init__.py — updated exports (all Phase 4 symbols)
- fasal_netra/pipeline/train_crop_clf.py — full CLI (LightGBM → deep training → ONNX export → crop map → ModelCard)
- tests/test_crop_clf.py — unit tests (LTAE, CrossAttentionFusion, DualBranchLTAE, DOYEmbedding, FocalLoss, LGBMClassifier, ParcelDataset)
