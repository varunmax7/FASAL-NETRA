#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# FASAL-NETRA — One-command demo runner
# Bharatiya Antariksh Hackathon 2026 · FloodGuard Solutions
#
# Usage:
#   ./scripts/demo.sh            # full pipeline + validation + API
#   ./scripts/demo.sh advisory   # advisory only (fast, no model training)
#   ./scripts/demo.sh validate   # run validation pack only
#   ./scripts/demo.sh api        # start API server only
# ─────────────────────────────────────────────────────────────────────────────
set -euo pipefail

MODE="${1:-full}"
PYTHON="${PYTHON:-python}"
VENV=".venv/bin/python"
[ -f "$VENV" ] && PYTHON="$VENV"

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  FASAL-NETRA · Crop Intelligence · FloodGuard Solutions  ║"
echo "║  Bharatiya Antariksh Hackathon 2026                       ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

case "$MODE" in

  # ── Full pipeline via Dagster ─────────────────────────────────────────────
  full)
    echo "▶ Mode: FULL PIPELINE (ARC → features → models → advisory → tiles → validation)"
    echo ""
    echo "Step 1/3  Building pipeline assets via Dagster..."
    $PYTHON -m dagster asset materialize \
      --select "arc_zarr_store,arc_manifest,ground_truth_labels,parcel_features,crop_classifier,phenology_estimator,stress_detector,spatial_cv_report,demo_parcels,advisory_record,advisory_sample_json,cog_tiles" \
      -m dagster_pipeline.definitions 2>&1 | grep -E "(INFO|SUCCESS|ERROR|WARNING|materialized|failed)" || true

    echo ""
    echo "Step 2/3  Generating validation pack..."
    $PYTHON scripts/run_validation.py

    echo ""
    echo "Step 3/3  Starting API server..."
    exec "$0" api
    ;;

  # ── Advisory only (fast) ──────────────────────────────────────────────────
  advisory)
    echo "▶ Mode: ADVISORY ONLY"
    echo ""
    echo "Running FAO-56 advisory engine for Nizamabad mandal, 2024-08-15..."
    $PYTHON -m fasal_netra.pipeline.run_advisory --n 8 --date 2024-08-15
    echo ""
    echo "✅  advisory_sample.json written → outputs/advisory_sample.json"
    echo "✅  GeoJSON written → outputs/advisory/nizamabad_kharif2024_kharif2024.geojson"
    ;;

  # ── Validation pack ───────────────────────────────────────────────────────
  validate)
    echo "▶ Mode: VALIDATION PACK"
    echo ""
    $PYTHON scripts/run_validation.py
    ;;

  # ── API server ────────────────────────────────────────────────────────────
  api)
    echo "▶ Mode: API SERVER"
    echo ""
    echo "Starting FastAPI backend at http://localhost:8000"
    echo "  → Swagger UI:  http://localhost:8000/docs"
    echo "  → OpenAPI JSON: http://localhost:8000/openapi.json"
    echo ""
    TEST_DATABASE_URL="sqlite+aiosqlite:///./demo.db" \
      $PYTHON -c "
import asyncio
from api.db.session import create_tables
from api.db.session import AsyncSessionLocal
from api.db.seed import run_seed
async def setup():
    await create_tables()
    async with AsyncSessionLocal() as db:
        await run_seed(db)
asyncio.run(setup())
print('DB seeded.')
"
    TEST_DATABASE_URL="sqlite+aiosqlite:///./demo.db" \
      $PYTHON -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
    ;;

  # ── Frontend ──────────────────────────────────────────────────────────────
  frontend)
    echo "▶ Mode: FRONTEND DEV SERVER"
    echo ""
    cd frontend && npm run dev
    ;;

  # ── Docker stack ──────────────────────────────────────────────────────────
  docker)
    echo "▶ Mode: DOCKER STACK"
    echo ""
    docker compose up -d postgis redis minio mlflow titiler
    echo "Waiting for services..."
    sleep 10
    docker compose up -d api dagster
    echo ""
    echo "Services:"
    echo "  API:         http://localhost:8000"
    echo "  API docs:    http://localhost:8000/docs"
    echo "  Dagster UI:  http://localhost:3000"
    echo "  MLflow:      http://localhost:5000"
    echo "  MinIO:       http://localhost:9001"
    echo "  TiTiler:     http://localhost:8080"
    ;;

  *)
    echo "Usage: $0 [full|advisory|validate|api|frontend|docker]"
    exit 1
    ;;
esac
