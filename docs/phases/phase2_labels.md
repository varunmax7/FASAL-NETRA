# Phase 2 — Ground Truth Labels
**Owner**: A2 (Label) · **Blocked by**: Phase 0 DoD · **Blocks**: Phase 3, Phase 4, Phase 5

## Goal
Produce verified ground-truth field polygons, crop class labels, phenology stage calendars, and weak stress event records for Nizamabad mandal, Kharif 2024.

## DoD artifacts
```
data/labels/fields_kharif2024.gpkg
data/labels/phenology_calendar.csv
data/labels/stress_events.csv
```

Validation checklist:
- [ ] `geopandas.read_file("data/labels/fields_kharif2024.gpkg")` succeeds
- [ ] ≥ 30 polygons per crop class (paddy_rice, cotton, maize, soybean), ≥ 20 fallow
- [ ] All `crop_class` values in `CROP_CLASSES` from `config/settings.py`
- [ ] CRS = EPSG:4326
- [ ] `phenology_calendar.csv` covers all 4 crop classes × 5 stages = 20 rows
- [ ] `stress_events.csv` has ≥ 50 records
- [ ] `pytest tests/test_labels.py -v` all green

## Data sources (priority order)

### Primary
1. **Telangana State Remote Sensing Applications Centre (TRAC)** crop map — request via data.telangana.gov.in
2. **Bhuvan LULC 2023–24** — download from bhuvan.nrsc.gov.in (LULC 50K layer)
3. **ICRISAT Telangana crop calendar** — from ICRISAT Village Dynamics South Asia dataset

### Secondary / fallback
4. **FAPAR / NDVI visual interpretation** in GEE — manual digitisation of clear S2 images from Jun 2024 + Aug 2024
5. **Google Earth Engine LSMS-ISA** agricultural field boundaries (sub-Saharan proxy — use only for fallow structure)
6. **FAO Global Administrative Unit Layers** for mandal boundaries

## Steps

### 2.1 Field polygon collection
```python
import geopandas as gpd
from shapely.geometry import box

# Step 1: Load Bhuvan LULC and clip to AOI
bhuvan = gpd.read_file("data/raw/bhuvan_lulc_telangana.shp")
aoi = gpd.GeoDataFrame(geometry=[box(77.95, 18.55, 78.45, 18.90)], crs="EPSG:4326")
fields_raw = gpd.clip(bhuvan, aoi)

# Step 2: Reclassify to CROP_CLASSES
class_map = {
    "Paddy": "paddy_rice",
    "Cotton": "cotton",
    "Maize": "maize",
    "Groundnut": "groundnut",
    # ...
}
fields_raw["crop_class"] = fields_raw["LULC_Class"].map(class_map)

# Step 3: Add sowing_date from ICRISAT calendar + jitter ±7 days
# Kharif 2024 typical sowing: paddy=Jun-15, cotton=Jun-20, maize=Jun-25, soybean=Jun-18
```

### 2.2 Phenology calendar
Construct from ICRISAT Telangana crop calendars:

| crop_class  | stage        | dap_start | dap_end |
|-------------|--------------|-----------|---------|
| paddy_rice  | germination  | 0         | 15      |
| paddy_rice  | vegetative   | 16        | 60      |
| paddy_rice  | reproductive | 61        | 90      |
| paddy_rice  | maturation   | 91        | 115     |
| paddy_rice  | harvest      | 116       | 135     |
| cotton      | germination  | 0         | 20      |
| cotton      | vegetative   | 21        | 60      |
| cotton      | reproductive | 61        | 100     |
| cotton      | maturation   | 101       | 150     |
| cotton      | harvest      | 151       | 180     |
| maize       | germination  | 0         | 12      |
| maize       | vegetative   | 13        | 45      |
| maize       | reproductive | 46        | 75      |
| maize       | maturation   | 76        | 95      |
| maize       | harvest      | 96        | 110     |
| soybean     | germination  | 0         | 15      |
| soybean     | vegetative   | 16        | 50      |
| soybean     | reproductive | 51        | 80      |
| soybean     | maturation   | 81        | 100     |
| soybean     | harvest      | 101       | 115     |

### 2.3 Weak stress event generation
```python
# Use NDWI anomaly from ARC as weak stress labels
# Only run after Phase 1 ARC is built (parallel phase, so coordinate)
import xarray as xr
import numpy as np

arc = xr.open_zarr("data/arc/nizamabad_kharif2024.zarr")
ndwi = arc["NDWI"]   # (time, y, x) z-scored

# For each field polygon: extract NDWI time series, flag anomalies
# stress_flag = 1 if NDWI_zscore < -1.5 and stage != "maturation"
```

### 2.4 Weak phenology label derivation (the moat feature)
```python
# For each field, derive per-time-step stage labels from sowing_date + phenology_calendar
# This creates dense training labels at ~zero annotation cost

from datetime import datetime, timedelta
import pandas as pd

calendar = pd.read_csv("data/labels/phenology_calendar.csv")

def get_stage(crop_class: str, date: str, sowing_date: str) -> str:
    dap = (datetime.fromisoformat(date) - datetime.fromisoformat(sowing_date)).days
    crop_cal = calendar[calendar.crop_class == crop_class]
    for _, row in crop_cal.iterrows():
        if row.dap_start <= dap <= row.dap_end:
            return row.stage
    return "harvest"  # beyond harvest window
```

### 2.5 Validation script (`tests/test_labels.py`)
```python
import geopandas as gpd
import pandas as pd
from config.settings import CROP_CLASSES, PHENOLOGY_STAGES

def test_fields_schema():
    gdf = gpd.read_file("data/labels/fields_kharif2024.gpkg")
    required_cols = {"field_id", "crop_class", "sowing_date", "harvest_date"}
    assert required_cols.issubset(set(gdf.columns))
    assert gdf.crs.to_epsg() == 4326

def test_minimum_labels_per_class():
    gdf = gpd.read_file("data/labels/fields_kharif2024.gpkg")
    counts = gdf.crop_class.value_counts()
    for cls in ["paddy_rice", "cotton", "maize", "soybean"]:
        assert counts.get(cls, 0) >= 30, f"Too few labels for {cls}"

def test_phenology_calendar_complete():
    cal = pd.read_csv("data/labels/phenology_calendar.csv")
    for crop in ["paddy_rice", "cotton", "maize", "soybean"]:
        stages = cal[cal.crop_class == crop]["stage"].tolist()
        assert set(stages) == set(PHENOLOGY_STAGES)
```

## Uniqueness hook
The **weak phenology labelling strategy** means we can generate ~tens-of-thousands of stage labels from just 150 field polygons + sowing dates. This is what makes the CRF trainable on a small AOI without field-by-field phenology observations. Emphasise this in the model card.

## Paste-ready agent prompt

> You are A2, the Label agent for FASAL-NETRA.
>
> Your goal: produce `data/labels/fields_kharif2024.gpkg`, `data/labels/phenology_calendar.csv`, and `data/labels/stress_events.csv` for Nizamabad mandal, Kharif 2024.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase2_labels.md` first.
> Target: ≥ 30 polygons per crop class (paddy_rice, cotton, maize, soybean). Use Bhuvan LULC + ICRISAT calendars as primary sources. Generate weak stress labels from NDWI anomaly detection on the ARC (coordinate with A1 — ARC must exist first for this step).
> Run `pytest tests/test_labels.py -v` when done.
> Write `echo "Phase 2 DoD met: $(date -u)" >> docs/status.md` when complete.
