# Phase 1 — Analysis-Ready Cube (ARC)
**Owner**: A1 (GeoData) · **Blocked by**: Phase 0 DoD · **Blocks**: Phase 3, Phase 4, Phase 5

## Goal
Download, preprocess, and fuse Sentinel-2 L2A + Sentinel-1 GRD for Nizamabad mandal, Kharif 2024 (Jun–Oct) into a single harmonised Zarr store that all ML agents consume.

## AOI
```python
AOI_BBOX = (77.95, 18.55, 78.45, 18.90)  # (min_lon, min_lat, max_lon, max_lat) — Nizamabad mandal
DATE_RANGE = ("2024-06-01", "2024-10-31")
NAME = "nizamabad_kharif2024"
```

## DoD artifact
```
data/arc/nizamabad_kharif2024.zarr
```

Validation checklist (must all pass before marking DoD met):
- [ ] `xr.open_zarr("data/arc/nizamabad_kharif2024.zarr")` succeeds
- [ ] Variables present: `B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12,NDVI,NDWI,LSWI,EVI,NDRE,LAI_proxy,VV,VH,VV_VH_ratio,RVI`
- [ ] Dims: `time` (≥12 steps), `y` and `x` at 10m resolution in EPSG:32643
- [ ] Attrs: `aoi_bbox`, `date_range`, `crs`, `resolution_m`, `cloud_masked_steps`
- [ ] No all-NaN time steps (at least one modality valid at every time step)
- [ ] `pytest tests/test_arc.py -v` all green

## Stack
- `eodag` or `sentinelsat` — Sentinel-2 scene download from Copernicus Data Space
- `pyroSAR` + SNAP — Sentinel-1 GRD terrain correction + speckle filter
- `stackstac` — STAC → xarray time-series assembly
- `rioxarray` — reprojection, resampling
- `xarray` + `zarr` + `dask` — cube operations + persistence

## Steps

### 1.1 Sentinel-2 ingestion (`fasal_netra/arc/sentinel2.py`)
```python
class Sentinel2Ingester:
    def load(self) -> xr.Dataset:
        # 1. Query STAC (Element84 earth-search or Copernicus STAC)
        # 2. Filter cloud_cover < S2_CLOUD_THRESHOLD (20%)
        # 3. Load with stackstac: bands = S2_BANDS, resolution = ARC_RESOLUTION_M, crs = ARC_CRS
        # 4. Compute spectral indices (NDVI, NDWI, LSWI, EVI, NDRE, LAI_proxy)
        # 5. Create 10-day median composites (ARC_TEMPORAL_FREQ)
        # 6. Apply cloud mask (SCL layer: keep classes 4,5,6,7)
        # 7. Return xr.Dataset with all bands + indices
```

**Spectral index formulas** (must match exactly — downstream models depend on these):
```python
NDVI  = (B08 - B04) / (B08 + B04)
NDWI  = (B03 - B08) / (B03 + B08)   # Gao 1996 — water content
LSWI  = (B08 - B11) / (B08 + B11)   # land surface water index
EVI   = 2.5 * (B08 - B04) / (B08 + 6*B04 - 7.5*B02 + 1)
NDRE  = (B08 - B05) / (B08 + B05)   # red-edge
LAI_proxy = 3.618 * EVI - 0.118     # empirical
```

### 1.2 Sentinel-1 ingestion (`fasal_netra/arc/sentinel1.py`)
```python
class Sentinel1Ingester:
    def load(self) -> xr.Dataset:
        # 1. Query ASF or Copernicus for S1 GRD, ASCENDING orbit, IW mode
        # 2. pyroSAR workflow: apply_orbit → thermal_noise_remove → border_noise_remove
        #    → calibrate → multilook → terrain_correct (SRTM 30m) → convert_to_dB
        # 3. Compute VV_VH_ratio = VV - VH (dB domain)
        # 4. Compute RVI = 4*VH / (VV + VH)   [Radar Vegetation Index]
        # 5. Clip to S1_PASS_DB_RANGE (-30, 0)
        # 6. Return xr.Dataset(VV, VH, VV_VH_ratio, RVI)
```

### 1.3 Fusion (`fasal_netra/arc/cube_builder.py`)
`ARCBuilder.build()` is already structured. Fill in:
- `_fuse()`: S1 reproject_match to S2 grid, time-axis union + forward-fill
- `_normalise()`: per-variable z-score, store mean/std in attrs
- `_attach_metadata()`: add `cloud_masked_steps` list

### 1.4 Validation script
Create `tests/test_arc.py`:
```python
def test_arc_variables():
    ds = xr.open_zarr("data/arc/nizamabad_kharif2024.zarr")
    expected = {"B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12",
                "NDVI","NDWI","LSWI","EVI","NDRE","LAI_proxy",
                "VV","VH","VV_VH_ratio","RVI"}
    assert expected.issubset(set(ds.data_vars))

def test_arc_no_all_nan_timesteps():
    ds = xr.open_zarr("data/arc/nizamabad_kharif2024.zarr")
    for t in range(len(ds.time)):
        assert not ds["NDVI"].isel(time=t).isnull().all()
```

## Uniqueness hook
Document `cloud_masked_steps` in the Zarr attrs — the list of time steps where S2 was fully cloud-masked and only SAR carried the signal. This is the empirical proof that the dual-branch architecture is necessary, not optional.

## Paste-ready agent prompt

> You are A1, the GeoData agent for FASAL-NETRA.
>
> Your only goal for this session: implement `Sentinel2Ingester.load()` in `fasal_netra/arc/sentinel2.py` and `Sentinel1Ingester.load()` in `fasal_netra/arc/sentinel1.py`, then verify `ARCBuilder.build()` produces a valid Zarr store at `data/arc/nizamabad_kharif2024.zarr`.
>
> AOI: bbox=(77.95, 18.55, 78.45, 18.90), dates=("2024-06-01","2024-10-31").
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase1_arc.md` before writing a single line of code.
> Read the existing `fasal_netra/arc/cube_builder.py` to understand the expected interface before implementing the ingesters.
> Run `pytest tests/test_arc.py -v` when done. All tests must pass before declaring DoD met.
> Write `echo "Phase 1 DoD met: $(date -u)" >> docs/status.md` when complete.
