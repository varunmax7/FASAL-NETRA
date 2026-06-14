# FASAL-NETRA

**AI-Driven Crop Type, Phenology & Moisture-Stress Intelligence**
**with Optical–SAR Fusion + Irrigation Advisory**

*Bharatiya Antariksh Hackathon 2026 · FloodGuard Solutions*

---

## One-line pitch

> FASAL-NETRA fuses optical and radar satellites into a cloud-proof crop intelligence engine that doesn't just map crops — it knows what growth stage each field is in, detects moisture stress correctly for that stage, and converts it into a defensible irrigation prescription using FAO water-balance physics.

---

## Architecture

```mermaid
flowchart TD
    subgraph SRC ["DATA SOURCES (Layer 0)"]
        S2["Sentinel-2 L2A\n(optical reflectance)"]
        S1["Sentinel-1 GRD\n(SAR backscatter)"]
        NISAR["NISAR / EOS-04\n(L-band, beta)"]
        ERA5["ERA5-Land\n(daily weather)"]
        AEF_EMB["AlphaEarth\nFoundations\n(pre-trained embeddings)"]
    end

    subgraph ARC ["ANALYSIS-READY CUBE  ← The Moat"]
        CUBE["Harmonised · Gap-filled\nCo-registered · STAC-indexed\nZarr store @ 10m · 10D composites\n20 variables per time step"]
    end

    subgraph ML ["ML INTELLIGENCE STACK"]
        direction TB
        CROP["Crop Type\nDual-Branch Classifier\nAEF + Gated Fusion\n9 classes · Focal Loss"]
        PHENO["Phenology Estimator\nBiGRU + Linear-chain CRF\nMonotonic order constraint\n5 stages"]
        STRESS["Stage-Conditioned\nStress Detector\nz-score rules + StressMLP\nMaturation FPR < 5%"]
    end

    subgraph PHY ["PHYSICS-IN-THE-LOOP"]
        FAO["FAO-56 Dual-Kc\nSoil-Water Balance\nETc · Dr · Ks · RAW/TAW\nIrrigation prescription"]
    end

    subgraph VALID ["VALIDATION"]
        SCV["Spatial Block CV\n5 folds · 500m buffer\nNo data leakage"]
    end

    subgraph SERVE ["SERVING"]
        API["FastAPI · PostGIS\nTiTiler COG tiles\nRedis advisory cache\nProvenance on every response"]
    end

    subgraph UI ["DASHBOARD"]
        FE["React + MapLibre + deck.gl\nCrop · Stress · Stage · Advisory layers\nTime slider · Field sidebar\nStress chart · Provenance panel"]
    end

    SRC --> ARC
    ARC --> ML
    AEF_EMB --> ML
    PHENO -->|stage sequence| STRESS
    STRESS -->|ml_stress_flags| FAO
    ERA5 --> FAO
    ML --> VALID
    VALID --> SERVE
    FAO --> SERVE
    SERVE --> UI
```

---

## Four technical moats

| # | Moat | What most teams do | What we do |
|---|------|--------------------|------------|
| 1 | **Phenology-conditioned stress** | Stage-agnostic NDWI threshold | Stage-stratified z-score — senescence ≠ drought |
| 2 | **Physics-in-the-loop irrigation** | Black-box ML number | FAO-56 dual-Kc SWB + ML cross-check + confidence score |
| 3 | **Cloud-gap-resilient fusion** | Drop cloudy scenes | Dual-branch AEF encoder — SAR carries signal through monsoon |
| 4 | **Order-constrained phenology** | Softmax per time step | Linear-chain CRF with monotonic transition mask — zero backward flips |

---

## Project structure

```
fasal-netra/
├── core/                   ← Pydantic v2 contracts (agent handoff validation)
│   └── contracts.py
├── config/
│   ├── aoi.yaml            ← AOI bbox + season (scope-locked)
│   └── settings.py         ← all constants (bands, classes, thresholds)
├── fasal_netra/            ← main Python package
│   ├── arc/                ← Phase 1: Sentinel-2 + Sentinel-1 → Zarr
│   ├── embeddings/         ← AEF encoder (shared backbone)
│   ├── models/             ← Phase 3–5: crop / phenology / stress models
│   ├── advisory/           ← Phase 7: FAO-56 irrigation advisor
│   ├── pipeline/           ← training + inference orchestration
│   └── utils/              ← spatial CV, visualizer, provenance
├── api/                    ← Phase 8: FastAPI REST + TiTiler
├── frontend/               ← Phase 9: React + MapLibre dashboard
├── dagster_pipeline/       ← Phase 10: Dagster orchestration
├── docker/                 ← Dockerfiles + PostGIS init SQL
├── docs/
│   ├── phases/             ← per-phase build specs + agent prompts
│   └── status.md           ← live build tracker
├── tests/                  ← pytest suite
├── docker-compose.yml      ← postgis · redis · minio · mlflow · titiler
└── pyproject.toml          ← uv-compatible project config
```

---

## Quick start

### 1. Start infrastructure
```bash
docker compose up -d
# Services: PostGIS :5432 · Redis :6379 · MinIO :9000/:9001 · MLflow :5000 · TiTiler :8080
```

### 2. Install Python environment (uv recommended)
```bash
pip install uv
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[dev,viz]"
```

### 3. Install pre-commit hooks
```bash
pre-commit install
pre-commit run --all-files   # first-time check
```

### 4. Run unit tests (no data needed)
```bash
pytest tests/ -m "not integration" -v
```

### 5. Validate contracts
```bash
python -c "from core.contracts import *; print('Contracts OK')"
```

---

## Agent build order

```
Phase 0 (A0) ─┬─ Phase 1 (A1 · ARC)    ─┐
              └─ Phase 2 (A2 · Labels)  ─┼─ Phase 3 (A3 · Crop)    ─┐
                                          └─ Phase 4 (A3 · Phenology)─┼─ Phase 5 (A3 · Stress)
                                                                       └─ Phase 6 (A3 · CV Report)
                                                                                   │
                                                    Phase 7 (A4 · Advisory) ───────┤
                                                                                   │
                                                    Phase 8 (A5 · API) ────────────┤
                                                               │                   │
                                               Phase 9 (A6)   │   Phase 10 (A7)   │
                                               Frontend        └── MLOps ──────────┘
```

Phases 1 + 2 run in **parallel**. Phases 3 + 4 run in **parallel**.

---

## AOI

**Nizamabad mandal, Telangana, India**
Bbox: `77.95°E, 18.55°N → 78.45°E, 18.90°N`
Season: Kharif 2024 · Jun–Oct 2024
Crops: paddy rice · cotton · maize · soybean · fallow

*Scope is intentionally narrow. Depth beats breadth.*

---

## Services (docker compose)

| Service | Port | Purpose |
|---------|------|---------|
| PostGIS | 5432 | Field polygons, advisory history, predictions |
| Redis | 6379 | Advisory cache (TTL=24h), inference queue |
| MinIO | 9000/9001 | Zarr ARC, model artefacts, COG tiles (S3-compatible) |
| MLflow | 5000 | Experiment tracking (params, metrics, model registry) |
| TiTiler | 8080 | COG tile serving for dashboard map layers |

---

## Data contracts

Every agent-to-agent handoff is validated by a Pydantic v2 model in `core/contracts.py`.
No phase starts until the upstream gate-out artifact deserialises cleanly.

| Contract | Validates |
|----------|-----------|
| `ARCManifest` | Zarr store has all 20 required variables, correct CRS, ≥12 time steps |
| `LabelSet` | ≥30 polygons per crop class, phenology calendar complete |
| `ModelCard` | Checkpoint exists, spatial CV metrics meet targets |
| `SpatialCVReport` | All 4 invariants: F1>0.75, zero backward transitions, FPR<5%, MLP>rule |
| `AdvisoryRecord` | ≥1 irrigation prescription, provenance block on every record |
| `FieldPrediction` | Monotonic stage sequence, consistent time-series lengths |

---

## References

- Allen, Pereira, Raes & Smith (1998). FAO Irrigation & Drainage Paper No. 56.
- Roberts et al. (2017). Cross-validation strategies for spatial data. *Ecography* 40: 913–929.
- Lin et al. (2017). Focal Loss for Dense Object Detection. *ICCV*.
- Lafferty, McCallum & Pereira (2001). Conditional Random Fields. *ICML*.
- Kim & van Zyl (2009). A Time-Series Approach to Estimate Soil Moisture Using Polarimetric Radar Data.
