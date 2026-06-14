# Phase 10 — MLOps / Pipeline Orchestration
**Owner**: A7 (MLOps/DevOps) · **Blocked by**: Phase 8 DoD · **Blocks**: —

## Goal
Wrap the full FASAL-NETRA pipeline in Dagster for reproducible, observable, scheduled runs. Package all services in Docker Compose. Set up MLflow experiment tracking and DVC for large artifact versioning.

## DoD artifacts
```
dagster_pipeline/
├── assets/
│   ├── arc_asset.py
│   ├── crop_model_asset.py
│   ├── phenology_asset.py
│   ├── stress_asset.py
│   └── advisory_asset.py
├── jobs/fasal_netra_job.py
├── schedules.py
└── workspace.yaml
docker/
├── Dockerfile.api
├── Dockerfile.frontend
├── Dockerfile.dagster
└── docker-compose.yml
```

Validation checklist:
- [ ] `docker compose up --build` brings up: API (8000), Frontend (5173), Dagster UI (3000), MLflow UI (5000), PostGIS (5432)
- [ ] Dagster `fasal_netra_job` materialises all assets in dependency order
- [ ] MLflow experiment `fasal-netra-kharif2024` shows runs for all three models
- [ ] DVC `dvc status` reports all large artifacts tracked
- [ ] `pytest tests/test_dagster.py -v` all green

## Dagster assets

### `dagster_pipeline/assets/arc_asset.py`
```python
from dagster import asset, AssetIn
from pathlib import Path

@asset(
    description="Build the Analysis-Ready Cube for Nizamabad Kharif 2024",
    group_name="data",
)
def nizamabad_arc():
    from fasal_netra.arc.cube_builder import ARCBuilder
    builder = ARCBuilder(
        aoi_bbox=(77.95, 18.55, 78.45, 18.90),
        date_range=("2024-06-01", "2024-10-31"),
        name="nizamabad_kharif2024",
    )
    ds = builder.build()
    assert "NDVI" in ds.data_vars
    return {"zarr_path": str(builder.store_path), "n_timesteps": len(ds.time)}
```

### `dagster_pipeline/assets/crop_model_asset.py`
```python
@asset(
    ins={"arc": AssetIn("nizamabad_arc"), "labels": AssetIn("field_labels")},
    description="Train DualBranchCropClassifier with spatial CV",
    group_name="models",
)
def crop_classifier(arc, labels):
    # Calls fasal_netra/pipeline/train_crop.py as a subprocess or direct import
    # Returns {"model_path": ..., "macro_f1": ..., "mlflow_run_id": ...}
```

### `dagster_pipeline/jobs/fasal_netra_job.py`
```python
from dagster import define_asset_job
from dagster_pipeline.assets import *

fasal_netra_job = define_asset_job(
    name="fasal_netra_full_pipeline",
    selection=[
        "nizamabad_arc",
        "field_labels",
        "crop_classifier",
        "phenology_estimator",
        "stress_detector",
        "irrigation_advisory",
    ],
)
```

## Docker setup

### `docker/docker-compose.yml`
```yaml
version: "3.9"
services:
  postgis:
    image: postgis/postgis:15-3.4
    environment:
      POSTGRES_DB: fasal_netra
      POSTGRES_USER: fasal
      POSTGRES_PASSWORD: netra2024
    ports: ["5432:5432"]
    volumes: ["pgdata:/var/lib/postgresql/data"]

  redis:
    image: redis:7-alpine
    ports: ["6379:6379"]

  api:
    build: {context: .., dockerfile: docker/Dockerfile.api}
    ports: ["8000:8000"]
    depends_on: [postgis, redis]
    environment:
      DATABASE_URL: postgresql+asyncpg://fasal:netra2024@postgis/fasal_netra
      REDIS_URL: redis://redis:6379

  frontend:
    build: {context: ../frontend, dockerfile: ../docker/Dockerfile.frontend}
    ports: ["5173:80"]
    depends_on: [api]

  dagster:
    build: {context: .., dockerfile: docker/Dockerfile.dagster}
    ports: ["3000:3000"]
    environment:
      DAGSTER_HOME: /opt/dagster/dagster_home

  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.12.0
    command: mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:///mlflow.db
    ports: ["5000:5000"]
    volumes: ["mlflow_data:/mlruns"]

volumes:
  pgdata:
  mlflow_data:
```

### `docker/Dockerfile.api`
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### `docker/Dockerfile.frontend`
```dockerfile
FROM node:20-alpine AS build
WORKDIR /app
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ .
RUN npm run build

FROM nginx:alpine
COPY --from=build /app/dist /usr/share/nginx/html
EXPOSE 80
```

## DVC setup
```bash
dvc init
dvc add data/arc/nizamabad_kharif2024.zarr
dvc add trained_models/
dvc remote add -d s3remote s3://fasal-netra-dvc  # or local remote
dvc push
```

## MLflow experiment structure
```
experiment: fasal-netra-kharif2024
├── run: crop_classifier_v1.0
│   ├── params: lr, batch_size, epochs, embed_dim, n_folds, buffer_m
│   ├── metrics: macro_f1_mean, macro_f1_std, per_class_f1_*
│   └── artifacts: model.pt, model_card.md, confusion_matrix.png
├── run: phenology_v1.0
│   ├── metrics: stage_accuracy_mean, backward_transitions_total
│   └── artifacts: model.pt, model_card.md
└── run: stress_v1.0
    ├── metrics: precision_mean, recall_mean, f1_mean, fpr_maturation
    └── artifacts: model.pt, model_card.md, shap_summary.png
```

## Paste-ready agent prompt

> You are A7, the MLOps/DevOps agent for FASAL-NETRA. Phase 10 — Pipeline Orchestration.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase10_mlops.md` before writing any files.
> Gate-in: Phase 8 DoD (live API) must be met.
>
> Tasks:
> 1. Implement all 5 Dagster asset files in `dagster_pipeline/assets/`
> 2. Implement `dagster_pipeline/jobs/fasal_netra_job.py` and `schedules.py`
> 3. Write all 4 Docker files in `docker/`
> 4. Write `docker/docker-compose.yml` — `docker compose up --build` must succeed
> 5. Initialize DVC and track `data/arc/` and `trained_models/`
> 6. Verify MLflow experiment exists with runs for all 3 models
> 7. Run `pytest tests/test_dagster.py -v` — all green
>
> Write `echo "Phase 10 DoD met: $(date -u)" >> docs/status.md` when complete.
