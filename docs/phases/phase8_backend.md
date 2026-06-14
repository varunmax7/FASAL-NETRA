# Phase 8 — Backend API
**Owner**: A5 (Backend) · **Blocked by**: Phase 6 + Phase 7 DoD · **Blocks**: Phase 9, Phase 10

## Goal
Build the FastAPI backend serving crop type maps, phenology, stress, and irrigation advisory as REST endpoints + COG tile service. Every response carries a provenance block.

## DoD artifacts
```
api/
├── main.py
├── routers/
│   ├── fields.py
│   ├── advisory.py
│   ├── tiles.py
│   └── health.py
├── models/schemas.py
├── db/connection.py
└── openapi.json          ← EXPORTED — this is the Phase 9 gate-in
```

Validation checklist:
- [ ] `uvicorn api.main:app` starts without error
- [ ] `GET /health` returns `{"status": "ok"}`
- [ ] `GET /fields?bbox=77.95,18.55,78.45,18.90` returns GeoJSON FeatureCollection
- [ ] `GET /advisory/1?date=2024-08-15` returns IrrigationPrescription JSON with provenance block
- [ ] `api/openapi.json` exists and is valid JSON
- [ ] `pytest tests/test_api.py -v` all green

## Stack
- `fastapi>=0.111` + `uvicorn[standard]`
- `sqlalchemy` + `asyncpg` + `geoalchemy2` — PostGIS
- `titiler-core` — COG tile serving
- `redis` — advisory cache (TTL = 24h)
- `pydantic v2` — schema validation + serialisation

## API schema (`api/models/schemas.py`)

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class Provenance(BaseModel):
    sources: List[str]
    arc_date_range: List[str]
    model_versions: Dict[str, str]
    generated_at: str

class IrrigationPrescriptionResponse(BaseModel):
    field_id: int
    decision_date: str
    irrigate: bool
    depth_mm: float
    volume_liters_ha: float
    days_until_critical: int
    current_depletion_mm: float
    raw_mm: float
    taw_mm: float
    stress_flag: bool
    stage: str
    ks: float
    confidence: float
    reasoning: str
    provenance: Provenance

class FieldResponse(BaseModel):
    type: str = "Feature"
    geometry: Dict[str, Any]
    properties: Dict[str, Any]

class FieldCollection(BaseModel):
    type: str = "FeatureCollection"
    features: List[FieldResponse]
    provenance: Provenance

class StressHistory(BaseModel):
    field_id: int
    dates: List[str]
    lswi_z: List[float]
    stress_flags: List[bool]
    severity: List[float]
    stages: List[str]
    provenance: Provenance

class PhenologyResponse(BaseModel):
    field_id: int
    dates: List[str]
    stages: List[str]
    stage_indices: List[int]
    transitions: List[int]   # 0=stay, 1=advance
    provenance: Provenance
```

## Endpoint implementations

### `api/routers/health.py`
```python
@router.get("/health")
async def health():
    return {"status": "ok", "version": "1.0.0", "model": "fasal-netra-kharif2024"}
```

### `api/routers/fields.py`
```python
@router.get("/fields", response_model=FieldCollection)
async def list_fields(bbox: Optional[str] = None, crop_class: Optional[str] = None):
    """
    Return GeoJSON FeatureCollection of field polygons.
    bbox: "min_lon,min_lat,max_lon,max_lat"
    """
    # Query PostGIS with ST_Intersects if bbox provided
    # Return FeatureCollection + provenance block
```

### `api/routers/advisory.py`
```python
@router.get("/advisory/{field_id}", response_model=IrrigationPrescriptionResponse)
async def get_advisory(field_id: int, date: str = Query(..., example="2024-08-15")):
    """
    Returns irrigation prescription for field_id on given date.
    Loads from Redis cache if available; runs advisory pipeline otherwise.
    """
    cache_key = f"advisory:{field_id}:{date}"
    cached = await redis.get(cache_key)
    if cached:
        return json.loads(cached)
    # Run pipeline: load models → run stress + phenology → FAO56 advisory
    prescription = await run_advisory_pipeline(field_id, date)
    await redis.set(cache_key, prescription.json(), ex=86400)
    return prescription
```

### `api/routers/tiles.py`
```python
# TiTiler-based COG tile serving
# Layers: crop_type, phenology_stage, stress_severity, irrigation_advisory
# Each layer is a pre-generated COG in outputs/{layer}_kharif2024.tif
@router.get("/tiles/{layer}/{z}/{x}/{y}.png")
async def get_tile(layer: str, z: int, x: int, y: int):
    ...
```

## COG generation (pre-step before API starts)
```python
# fasal_netra/pipeline/generate_cogs.py
# Run inference over entire AOI → raster → COG
# Layers to generate:
#   outputs/crop_type_kharif2024.tif
#   outputs/phenology_stage_{date}_kharif2024.tif   (one per time step)
#   outputs/stress_severity_{date}_kharif2024.tif
#   outputs/irrigation_advisory_{date}_kharif2024.tif
```

## PostGIS setup
```sql
-- Schema: fasal_netra
CREATE TABLE fields (
    field_id    INTEGER PRIMARY KEY,
    geom        GEOMETRY(Polygon, 4326),
    crop_class  TEXT,
    sowing_date DATE,
    harvest_date DATE,
    mandal      TEXT,
    source      TEXT,
    confidence  FLOAT
);
CREATE INDEX ON fields USING GIST(geom);
```

## Paste-ready agent prompt

> You are A5, the Backend agent for FASAL-NETRA. Phase 8 — REST API.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase8_backend.md` before writing code.
> Gate-in: `outputs/spatial_cv_report.json` (Phase 6) and `outputs/advisory_sample.json` (Phase 7) must exist.
>
> Tasks:
> 1. Set up PostGIS schema and load `data/labels/fields_kharif2024.gpkg`
> 2. Generate COG rasters for crop_type, phenology_stage, stress_severity layers
> 3. Implement `api/models/schemas.py` (Pydantic v2)
> 4. Implement all four routers (health, fields, advisory, tiles)
> 5. Wire Redis caching for advisory endpoint
> 6. Export `api/openapi.json` via `python -c "import json; from api.main import app; print(json.dumps(app.openapi()))"`
> 7. Run `pytest tests/test_api.py -v` — all green
>
> CRITICAL: every JSON response must include a `provenance` block (see CLAUDE.md §4 rule 3).
> Write `echo "Phase 8 DoD met: $(date -u)" >> docs/status.md` when complete.
