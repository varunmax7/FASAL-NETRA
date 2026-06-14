"""
FASAL-NETRA global configuration — edit here or override via Hydra / env vars.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple


# ── Sentinel-2 band configuration ─────────────────────────────────────────────
S2_BANDS: List[str] = [
    "B02", "B03", "B04",   # Blue, Green, Red   (10 m)
    "B05", "B06", "B07",   # Red-Edge 1-3       (20 m → resampled)
    "B08",                  # NIR                (10 m)
    "B8A",                  # Red-Edge 4         (20 m)
    "B11", "B12",           # SWIR 1-2           (20 m)
]

S2_SCALE: float = 1e-4       # DN → reflectance
S2_CLOUD_THRESHOLD: int = 20  # max cloud cover % for scene download

# ── Sentinel-1 SAR configuration ──────────────────────────────────────────────
S1_POLARIZATIONS: List[str] = ["VV", "VH"]
S1_ORBIT: str = "ASCENDING"   # or "DESCENDING"
S1_PASS_DB_RANGE: Tuple[float, float] = (-30.0, 0.0)  # valid dB range after GRD processing

# ── ARC (Analysis-Ready Cube) settings ────────────────────────────────────────
ARC_RESOLUTION_M: int = 10         # target spatial resolution
ARC_TEMPORAL_FREQ: str = "10D"     # composite period
ARC_CRS: str = "EPSG:32643"        # UTM Zone 43N (covers most of India)
ARC_FILL_VALUE: float = float("nan")

# ── AlphaEarth Foundations (AEF) encoder ──────────────────────────────────────
AEF_EMBED_DIM: int = 64
AEF_INPUT_BANDS: int = len(S2_BANDS) + len(S1_POLARIZATIONS)  # 12 optical + 2 SAR
AEF_TEMPORAL_DEPTH: int = 24        # time steps in one season
AEF_PATCH_SIZE: int = 16            # pixels per patch (for ViT-style)

# ── Crop classification ───────────────────────────────────────────────────────
CROP_CLASSES: List[str] = [
    "paddy_rice",
    "wheat",
    "sugarcane",
    "cotton",
    "groundnut",
    "maize",
    "soybean",
    "fallow",
    "non_agricultural",
]
NUM_CROP_CLASSES: int = len(CROP_CLASSES)

# ── Phenology stages ──────────────────────────────────────────────────────────
PHENOLOGY_STAGES: List[str] = [
    "germination",    # 0
    "vegetative",     # 1
    "reproductive",   # 2
    "maturation",     # 3
    "harvest",        # 4
]
NUM_STAGES: int = len(PHENOLOGY_STAGES)

# ── Stress detection ──────────────────────────────────────────────────────────
STRESS_THRESHOLD_PER_STAGE: dict = {
    # (NDWI_z_score threshold below which stress is triggered)
    "germination":   -1.0,
    "vegetative":    -1.2,
    "reproductive":  -0.8,   # most sensitive stage
    "maturation":    -2.5,   # natural senescence — high tolerance
    "harvest":       -3.0,   # mostly irrelevant
}

# ── FAO-56 irrigation advisory ────────────────────────────────────────────────
FAO56_SOIL_PARAMS: dict = {
    "thetaFC":  0.34,   # field capacity (m³/m³)  — loamy soil default
    "thetaWP":  0.15,   # wilting point
    "thetaI":   0.25,   # initial soil water content
    "Zr":       0.5,    # root zone depth (m)
    "p":        0.5,    # depletion fraction before stress
}
FAO56_CLIMATE_PARAMS: dict = {
    "Kcb_ini":  0.15,
    "Kcb_mid":  1.10,
    "Kcb_end":  0.35,
}

# ── Spatial cross-validation ──────────────────────────────────────────────────
SPATIAL_CV_FOLDS: int = 5
SPATIAL_CV_BUFFER_M: float = 500.0   # exclusion buffer between train/test

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
RAW_DIR: Path = DATA_DIR / "raw"
ARC_DIR: Path = DATA_DIR / "arc"
LABELS_DIR: Path = DATA_DIR / "labels"
FEATURES_DIR: Path = DATA_DIR / "features"
MODELS_DIR: Path = BASE_DIR / "trained_models"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

for _d in [RAW_DIR, ARC_DIR, LABELS_DIR, FEATURES_DIR, MODELS_DIR, OUTPUTS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)
