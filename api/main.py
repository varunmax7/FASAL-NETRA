"""
FASAL-NETRA FastAPI backend — Phase 8.

Endpoints
─────────
  GET  /                           — health check
  GET  /farm/{id}/summary          — crop + stage + stress + advisory + provenance
  GET  /farm/{id}/history          — time-series stress / stage
  GET  /tiles/{layer}/{z}/{x}/{y}  — XYZ tiles (crop / stress / phenology / irrigation)
  GET  /tiles/metadata             — available layers
  POST /analyze                    — async inference job (Dagster in prod)
  GET  /analyze/{job_id}           — job status
  GET  /field/{id}/explain         — SHAP feature drivers
  GET  /openapi.json               — OpenAPI schema (FastAPI auto-generated)
  GET  /docs                       — Swagger UI
  GET  /redoc                      — ReDoc UI
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.routers import analyze, explain, farm, tiles
from core.contracts import ProvenanceBlock

_VERSION = "1.0.0"
_AOI     = "nizamabad_kharif2024"
_SEASON  = "kharif2024"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Create DB tables on startup (idempotent)."""
    from api.db.session import create_tables
    await create_tables()
    yield


app = FastAPI(
    title       = "FASAL-NETRA API",
    description = (
        "Physics-in-the-loop crop intelligence API. "
        "Fuses Sentinel-2 optical + Sentinel-1 SAR to deliver crop type, "
        "growth stage, moisture stress, and FAO-56 irrigation prescriptions "
        "for Nizamabad mandal, Kharif 2024. "
        "Every response includes a provenance block traceable to agronomic equations."
    ),
    version     = _VERSION,
    contact     = {"name": "FloodGuard Solutions", "email": "dhanyabulla7@gmail.com"},
    license_info= {"name": "MIT"},
    lifespan    = lifespan,
)

# CORS — allow frontend dev server and ISRO reviewer
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(farm.router)
app.include_router(tiles.router)
app.include_router(analyze.router)
app.include_router(explain.router)


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/", tags=["health"])
async def health() -> dict:
    return {
        "status":    "ok",
        "version":   _VERSION,
        "aoi":       _AOI,
        "season":    _SEASON,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "endpoints": [
            "/farm/{id}/summary",
            "/farm/{id}/history",
            "/tiles/{layer}/{z}/{x}/{y}.png",
            "/tiles/metadata",
            "/analyze",
            "/analyze/{job_id}",
            "/field/{id}/explain",
            "/docs",
            "/openapi.json",
        ],
        "provenance": ProvenanceBlock(
            sources          = ["FASAL-NETRA API v1.0.0"],
            acquisition_date = "2024-06-01",
            model_version    = f"v{_VERSION}",
            confidence       = 1.0,
        ).model_dump(),
    }


@app.get("/fields", tags=["health"])
async def list_fields(limit: int = 20) -> JSONResponse:
    """Quick field inventory — returns all seeded field_ids and crop classes."""
    from api.db.session import AsyncSessionLocal
    from api.db.models import Field
    from sqlalchemy import select

    async with AsyncSessionLocal() as db:
        q = select(Field).limit(limit)
        result = await db.execute(q)
        fields = result.scalars().all()
    return JSONResponse({
        "fields": [
            {"field_id": f.field_id, "crop_class": f.crop_class,
             "mandal": f.mandal, "confidence": f.confidence}
            for f in fields
        ],
        "provenance": ProvenanceBlock(
            sources=["PostGIS fields table"],
            acquisition_date="2024-06-01",
            model_version=f"v{_VERSION}",
            confidence=1.0,
        ).model_dump(),
    })


# ── Export OpenAPI schema on startup ──────────────────────────────────────────

def export_openapi(path: str = "api/openapi.json") -> None:
    """Write api/openapi.json — called from the CLI / CI pipeline."""
    import json
    from pathlib import Path
    schema = app.openapi()
    Path(path).write_text(json.dumps(schema, indent=2))
    print(f"OpenAPI schema written → {path}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
