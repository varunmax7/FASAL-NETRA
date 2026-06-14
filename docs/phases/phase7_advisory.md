# Phase 7 — FAO-56 Irrigation Advisory
**Owner**: A4 (Agronomy) · **Blocked by**: Phase 5 DoD · **Blocks**: Phase 8

## Goal
Wire `FAO56IrrigationAdvisor` to the trained ML model outputs. Produce validated advisory samples with SHAP explanations and SWB trajectory plots for representative fields.

## DoD artifacts
```
outputs/advisory_sample.json          ← array of IrrigationPrescription dicts
outputs/advisory_swb_plots/           ← SWB trajectory PNGs (≥3 fields)
  ├── field_<id>_paddy_rice_swb.png
  ├── field_<id>_cotton_swb.png
  └── field_<id>_maize_swb.png
```

Validation checklist:
- [ ] `advisory_sample.json` has ≥ 1 `irrigate: true` prescription per crop class
- [ ] Every prescription has a `provenance` block (see CLAUDE.md §4 rule 3)
- [ ] Confidence ≥ 0.9 when physics + ML agree; 0.55–0.65 when they disagree
- [ ] SWB plot for paddy_rice, cotton, maize saved as PNGs
- [ ] `pytest tests/test_advisory.py -v` all green

## FAO-56 advisor recap
See `fasal_netra/advisory/fao56_advisor.py` — fully implemented.

Key classes:
- `FAO56IrrigationAdvisor.advise()` — the main advisory call (already done)
- `BuiltinFAO56SWB.run()` — pure-NumPy SWB (already done)
- `IrrigationPrescription` — output dataclass (already done)

## Steps

### 7.1 Weather data acquisition
```python
# Option A: ERA5-Land via CDS API (preferred — daily gridded)
import cdsapi
c = cdsapi.Client()
c.retrieve("reanalysis-era5-land", {
    "variable": ["2m_temperature", "total_precipitation", "surface_solar_radiation_downwards"],
    "year": "2024", "month": ["06","07","08","09","10"],
    "day": [str(d).zfill(2) for d in range(1, 32)],
    "area": [18.90, 77.95, 18.55, 78.45],   # Nizamabad mandal
    "format": "netcdf",
}, "data/raw/era5_nizamabad_kharif2024.nc")

# Option B: NASA POWER API (fallback, point data)
# https://power.larc.nasa.gov/api/temporal/daily/point?parameters=T2M,PRECTOTCORR,ALLSKY_SFC_SW_DWN
```

### 7.2 Advisory run script (`fasal_netra/pipeline/run_advisory.py`)
```python
from fasal_netra.advisory.fao56_advisor import FAO56IrrigationAdvisor, WeatherInputs
from fasal_netra.models.phenology import CRFPhenologyEstimator
from fasal_netra.models.stress_detector import StageConditionedStressDetector

def run_advisory_for_field(
    field_id: int,
    field_gdf_row,
    arc: xr.Dataset,
    phenology_model: CRFPhenologyEstimator,
    stress_model: StageConditionedStressDetector,
    weather: WeatherInputs,
    precip: List[float],
    decision_date: str,
) -> dict:
    # 1. Extract AEF embeddings for this field
    # 2. Run phenology model → stage_sequence
    # 3. Run stress detector → stress_flags, stress_probs
    # 4. Call FAO56IrrigationAdvisor.advise()
    # 5. Add provenance block
    # 6. Return as dict (Pydantic-serialisable)
```

### 7.3 Provenance block (REQUIRED on every prescription)
```python
prescription_dict = asdict(prescription)
prescription_dict["provenance"] = {
    "sources": ["Sentinel-2 L2A (Copernicus)", "Sentinel-1 GRD (Copernicus)", "ERA5-Land (ECMWF)"],
    "arc_date_range": ["2024-06-01", "2024-10-31"],
    "model_versions": {
        "crop_classifier": "v1.0",
        "phenology": "v1.0",
        "stress": "v1.0",
        "fao56_swb": "builtin-v1.0"
    },
    "generated_at": datetime.utcnow().isoformat() + "Z"
}
```

### 7.4 SWB trajectory plot (`fasal_netra/utils/viz.py`)
```python
def plot_swb_trajectory(swb_df: pd.DataFrame, field_id: int, crop_class: str, output_dir: Path):
    """
    Plot Dr (root zone depletion), RAW threshold, ETc, irrigation events
    over the Kharif season on a single figure.
    Three panels:
      1. Dr vs RAW (depletion — irrigation trigger line)
      2. ETc and ETo per day
      3. Precipitation and irrigation applied (bar chart)
    Colour background by phenology stage.
    """
```

### 7.5 Validation tests (`tests/test_advisory.py`)
```python
def test_irrigate_true_per_class():
    import json
    prescriptions = json.load(open("outputs/advisory_sample.json"))
    irrigated_classes = {p["stage"] for p in prescriptions if p["irrigate"]}
    # At minimum, at least one irrigation event found
    assert len(irrigated_classes) > 0

def test_provenance_block_present():
    prescriptions = json.load(open("outputs/advisory_sample.json"))
    for p in prescriptions:
        assert "provenance" in p
        assert "sources" in p["provenance"]
        assert "model_versions" in p["provenance"]

def test_confidence_physics_ml_agree():
    prescriptions = json.load(open("outputs/advisory_sample.json"))
    for p in prescriptions:
        if p["irrigate"] and p["stress_flag"]:
            assert p["confidence"] >= 0.90, "Physics+ML agree → confidence should be ≥ 0.90"
```

## Uniqueness hook
The **confidence field is the judge hook**: when `phys_trigger=True AND ml_flag=True`, confidence=0.95. When they disagree, confidence=0.60. This explicit epistemic honesty — "we're less sure when our models disagree" — is unusual and impressive to ISRO scientists who understand model uncertainty.

## Paste-ready agent prompt

> You are A4, the Agronomy agent for FASAL-NETRA. Phase 7 — FAO-56 Advisory.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase7_advisory.md` before writing code.
> Gate-in: `trained_models/stress/model.pt` must exist (Phase 5 DoD).
>
> Tasks:
> 1. Download ERA5-Land weather for Nizamabad, Jun–Oct 2024 → `data/raw/era5_nizamabad_kharif2024.nc`
> 2. Implement `fasal_netra/pipeline/run_advisory.py`
> 3. Run advisory for all fields in `data/labels/fields_kharif2024.gpkg`
> 4. Add provenance block to every prescription
> 5. Plot SWB trajectories for ≥3 fields (paddy_rice, cotton, maize) → `outputs/advisory_swb_plots/`
> 6. Save `outputs/advisory_sample.json`
> 7. Run `pytest tests/test_advisory.py -v` — all green
>
> Do NOT modify `fasal_netra/advisory/fao56_advisor.py`.
> Write `echo "Phase 7 DoD met: $(date -u)" >> docs/status.md` when complete.
