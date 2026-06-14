-- FASAL-NETRA PostGIS schema initialisation
-- Runs automatically on first container start.

CREATE EXTENSION IF NOT EXISTS postgis;
CREATE EXTENSION IF NOT EXISTS postgis_topology;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── Fields ────────────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS fields (
    field_id       INTEGER PRIMARY KEY,
    geom           GEOMETRY(Polygon, 4326) NOT NULL,
    crop_class     TEXT NOT NULL,
    sowing_date    DATE,
    harvest_date   DATE,
    mandal         TEXT,
    source         TEXT,
    confidence     FLOAT DEFAULT 1.0,
    created_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_fields_geom ON fields USING GIST(geom);
CREATE INDEX IF NOT EXISTS idx_fields_crop  ON fields(crop_class);

-- ── Field predictions (per time step) ────────────────────────────────────────
CREATE TABLE IF NOT EXISTS field_predictions (
    id             BIGSERIAL PRIMARY KEY,
    field_id       INTEGER REFERENCES fields(field_id),
    composite_date DATE NOT NULL,
    stage          TEXT,
    stage_index    INTEGER,
    lswi_z         FLOAT,
    ndwi_z         FLOAT,
    stress_flag    BOOLEAN DEFAULT FALSE,
    stress_prob    FLOAT,
    severity       FLOAT,
    crop_prob      FLOAT,
    gate_value     FLOAT,
    model_version  TEXT,
    created_at     TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(field_id, composite_date)
);

CREATE INDEX IF NOT EXISTS idx_fp_field_date ON field_predictions(field_id, composite_date);

-- ── Advisory prescriptions ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS advisory_prescriptions (
    id                    BIGSERIAL PRIMARY KEY,
    field_id              INTEGER REFERENCES fields(field_id),
    decision_date         DATE NOT NULL,
    irrigate              BOOLEAN NOT NULL,
    depth_mm              FLOAT,
    volume_liters_ha      FLOAT,
    days_until_critical   INTEGER,
    current_depletion_mm  FLOAT,
    raw_mm                FLOAT,
    taw_mm                FLOAT,
    stress_flag           BOOLEAN,
    stage                 TEXT,
    ks                    FLOAT,
    confidence            FLOAT,
    reasoning             TEXT,
    provenance            JSONB,
    created_at            TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(field_id, decision_date)
);

CREATE INDEX IF NOT EXISTS idx_adv_field_date ON advisory_prescriptions(field_id, decision_date);

-- ── ARC manifests ─────────────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS arc_manifests (
    id              BIGSERIAL PRIMARY KEY,
    aoi_name        TEXT UNIQUE NOT NULL,
    zarr_path       TEXT,
    bbox            JSONB,
    date_range      JSONB,
    crs             TEXT,
    resolution_m    INTEGER,
    n_timesteps     INTEGER,
    variables       JSONB,
    provenance      JSONB,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

-- ── MLflow experiment link ────────────────────────────────────────────────────
CREATE TABLE IF NOT EXISTS model_cards (
    id              BIGSERIAL PRIMARY KEY,
    model_name      TEXT NOT NULL,
    phase           INTEGER,
    mlflow_run_id   TEXT,
    checkpoint_path TEXT,
    metrics         JSONB,
    provenance      JSONB,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
