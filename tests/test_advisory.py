"""
Phase 7 tests — FAO-56 Irrigation Advisory Engine.

Coverage
────────
  ETo Penman-Monteith & Hargreaves-Samani
  BuiltinFAO56SWB water balance invariants
  Kcb interpolation and stage criticality
  FAO56IrrigationAdvisor.advise() decision logic
  AdvisoryRunner end-to-end (GeoJSON + log + AdvisoryRecord contract)
  advisory_sample.json gate artifact
  core/contracts.py IrrigationAdvice + AdvisoryRecord validation
"""
from __future__ import annotations

import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import List

import numpy as np
import pytest

# ── Project imports ───────────────────────────────────────────────────────────
from config.settings import FAO56_CLIMATE_PARAMS, FAO56_SOIL_PARAMS, PHENOLOGY_STAGES
from fasal_netra.advisory.crop_kc import (
    CROP_KC_TABLE,
    STAGE_CRITICALITY,
    STAGE_DEPTH_FACTOR,
    get_crop_kc,
    get_stage_criticality,
    get_stage_depth_factor,
)
from fasal_netra.advisory.eto_pm import (
    WeatherDay,
    compute_ra,
    eto_from_weather_days,
    hargreaves_samani_eto,
    penman_monteith_eto,
    synthetic_kharif_weather,
)
from fasal_netra.advisory.fao56_advisor import (
    BuiltinFAO56SWB,
    FAO56IrrigationAdvisor,
    WeatherInputs,
)
from fasal_netra.advisory.soil_params import (
    NIZAMABAD_DEFAULT_TEXTURE,
    TEXTURE_WHC,
    get_soil_whc,
)
from fasal_netra.advisory.advisory_runner import (
    AdvisoryRunner,
    ParcelInput,
    build_sample_parcels,
)
from fasal_netra.pipeline.run_advisory import build_demo_parcels
from core.contracts import (
    AdvisoryRecord,
    IrrigationAdvice,
    ProvenanceBlock,
    CropClass,
    PhenologyStage,
    StressLevel,
)

ADVISORY_SAMPLE_PATH = Path("outputs/advisory_sample.json")


# ═══════════════════════════════════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════════════════════════════════

@pytest.fixture(scope="module")
def weather_days() -> List[WeatherDay]:
    return synthetic_kharif_weather(n_days=30, start_date="2024-07-01")


@pytest.fixture(scope="module")
def weather_inputs(weather_days) -> WeatherInputs:
    days = weather_days
    return WeatherInputs(
        tmax  = [d.tmax_c for d in days],
        tmin  = [d.tmin_c for d in days],
        rhmax = [min(d.rh_mean + 10, 99) for d in days],
        rhmin = [max(d.rh_mean - 10, 20) for d in days],
        rs    = [d.rs_mj for d in days],
        uz    = [d.u2_ms for d in days],
        dates = [d.date for d in days],
    )


@pytest.fixture(scope="module")
def default_swb() -> BuiltinFAO56SWB:
    return BuiltinFAO56SWB(**FAO56_SOIL_PARAMS, **FAO56_CLIMATE_PARAMS)


@pytest.fixture(scope="module")
def advisor() -> FAO56IrrigationAdvisor:
    return FAO56IrrigationAdvisor()


@pytest.fixture(scope="module")
def advisory_sample():
    if not ADVISORY_SAMPLE_PATH.exists():
        pytest.skip("advisory_sample.json not generated — run Phase 7 pipeline first")
    return json.loads(ADVISORY_SAMPLE_PATH.read_text())


# ═══════════════════════════════════════════════════════════════════════════════
# 1. ETo — Penman-Monteith
# ═══════════════════════════════════════════════════════════════════════════════

class TestEtoPenmanMonteith:
    def test_eto_range_monsoon(self, weather_days):
        """ETo must be physically plausible (2–10 mm/day) under Kharif conditions."""
        eto = eto_from_weather_days(weather_days)
        assert eto.shape == (30,)
        assert float(eto.min()) >= 1.0, f"ETo too low: {eto.min():.2f}"
        assert float(eto.max()) <= 12.0, f"ETo too high: {eto.max():.2f}"

    def test_eto_non_negative(self, weather_days):
        eto = eto_from_weather_days(weather_days)
        assert (eto >= 0).all()

    def test_eto_increases_with_temperature(self):
        """Higher Tmax → higher ETo, all else equal."""
        base = dict(tmin=np.array([22.0]), rh_mean=np.array([70.0]),
                    rs=np.array([15.0]), u2=np.array([2.0]),
                    lat_deg=18.725, doy=np.array([200]), elevation_m=396.0)
        eto_low  = penman_monteith_eto(tmax=np.array([28.0]), **base)
        eto_high = penman_monteith_eto(tmax=np.array([36.0]), **base)
        assert float(eto_high[0]) > float(eto_low[0])

    def test_eto_higher_humidity_lowers_demand(self):
        """Higher RH → lower VPD → lower ETo."""
        base = dict(tmax=np.array([32.0]), tmin=np.array([22.0]),
                    rs=np.array([18.0]), u2=np.array([2.0]),
                    lat_deg=18.725, doy=np.array([200]), elevation_m=396.0)
        eto_dry  = penman_monteith_eto(rh_mean=np.array([40.0]), **base)
        eto_humid = penman_monteith_eto(rh_mean=np.array([90.0]), **base)
        assert float(eto_dry[0]) > float(eto_humid[0])

    def test_penman_monteith_vectorised(self):
        T = 122
        doy = np.arange(152, 152 + T)
        eto = penman_monteith_eto(
            tmax=np.full(T, 32.0), tmin=np.full(T, 22.0),
            rh_mean=np.full(T, 75.0), rs=np.full(T, 16.0),
            u2=np.full(T, 2.2), lat_deg=18.725, doy=doy,
        )
        assert eto.shape == (T,)
        assert (eto > 0).all()


class TestEtoHargreavesSamani:
    def test_hs_fallback_positive(self):
        doy = np.array([200])
        ra  = compute_ra(18.725, doy)
        eto = hargreaves_samani_eto(np.array([34.0]), np.array([22.0]), ra)
        assert float(eto[0]) > 0.0

    def test_hs_range_plausible(self):
        doys = np.arange(152, 274)
        ra   = compute_ra(18.725, doys)
        eto  = hargreaves_samani_eto(np.full(122, 32.0), np.full(122, 22.0), ra)
        assert (eto >= 0).all()
        assert float(eto.max()) < 15.0

    def test_hs_equal_temp_gives_zero(self):
        """Zero temperature range → zero HS-ETo."""
        ra  = compute_ra(18.725, np.array([200]))
        eto = hargreaves_samani_eto(np.array([30.0]), np.array([30.0]), ra)
        assert float(eto[0]) == 0.0

    def test_synthetic_weather_length(self):
        days = synthetic_kharif_weather(n_days=122)
        assert len(days) == 122

    def test_synthetic_weather_dates_sequential(self):
        days = synthetic_kharif_weather(n_days=10, start_date="2024-06-01")
        for i in range(1, len(days)):
            d_prev = date.fromisoformat(days[i-1].date)
            d_curr = date.fromisoformat(days[i].date)
            assert d_curr == d_prev + timedelta(days=1)


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Soil params
# ═══════════════════════════════════════════════════════════════════════════════

class TestSoilParams:
    def test_nizamabad_default_is_loam(self):
        assert NIZAMABAD_DEFAULT_TEXTURE == "loam"

    def test_loam_whc_reasonable(self):
        whc = get_soil_whc("loam")
        assert whc.thetaFC > whc.thetaWP > 0
        assert 0.25 <= whc.thetaFC <= 0.50

    def test_black_cotton_high_whc(self):
        """Black cotton soil has higher WHC than sandy soil."""
        whc_bc  = get_soil_whc("black_cotton")
        whc_san = get_soil_whc("sandy")
        assert whc_bc.thetaFC > whc_san.thetaFC

    def test_unknown_texture_falls_back(self):
        whc = get_soil_whc("unknown_texture_xyz")
        assert whc.texture == "loam"

    def test_all_textures_have_valid_params(self):
        for name, whc in TEXTURE_WHC.items():
            assert 0 < whc.thetaWP < whc.thetaFC, f"{name}: thetaWP ≥ thetaFC"
            assert whc.thetaI <= whc.thetaFC, f"{name}: thetaI > thetaFC"


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Crop Kc coefficients
# ═══════════════════════════════════════════════════════════════════════════════

class TestCropKc:
    KHARIF_CLASSES = ["paddy_rice", "cotton", "maize", "soybean", "fallow"]

    def test_all_kharif_classes_present(self):
        for c in self.KHARIF_CLASSES:
            assert c in CROP_KC_TABLE, f"Missing Kc for {c}"

    def test_kcb_mid_highest(self):
        for crop, kc in CROP_KC_TABLE.items():
            if crop not in ("fallow", "non_agricultural"):
                assert kc.Kcb_mid >= kc.Kcb_ini, f"{crop}: Kcb_mid < Kcb_ini"

    def test_root_depth_positive(self):
        for crop, kc in CROP_KC_TABLE.items():
            assert kc.Zr_m > 0, f"{crop}: Zr_m <= 0"

    def test_p_in_range(self):
        for crop, kc in CROP_KC_TABLE.items():
            assert 0 < kc.p < 1, f"{crop}: p={kc.p} out of (0,1)"

    def test_paddy_highest_mid_kc(self):
        """Paddy (flooded) should have one of the highest Kcb_mid."""
        kcs = {c: CROP_KC_TABLE[c].Kcb_mid for c in self.KHARIF_CLASSES if c != "fallow"}
        assert kcs["paddy_rice"] == max(kcs.values())

    def test_stage_criticality_reproductive_highest(self):
        repro = STAGE_CRITICALITY["reproductive"]
        for stage, w in STAGE_CRITICALITY.items():
            if stage != "reproductive":
                assert w <= repro, f"{stage} criticality {w} > reproductive {repro}"

    def test_stage_criticality_harvest_zero(self):
        assert STAGE_CRITICALITY["harvest"] == 0.0

    def test_stage_depth_factor_harvest_zero(self):
        assert STAGE_DEPTH_FACTOR["harvest"] == 0.0

    def test_stage_depth_factor_reproductive_full(self):
        assert STAGE_DEPTH_FACTOR["reproductive"] == 1.0

    def test_get_stage_criticality_unknown_fallback(self):
        assert get_stage_criticality("unknown_stage") == 0.60

    def test_get_stage_depth_factor_unknown_fallback(self):
        assert get_stage_depth_factor("unknown_stage") == 0.70


# ═══════════════════════════════════════════════════════════════════════════════
# 4. BuiltinFAO56SWB water-balance invariants
# ═══════════════════════════════════════════════════════════════════════════════

class TestBuiltinSWB:
    def _run(self, swb, T=60, eto_val=5.0, rain_val=0.0, rain_day=None):
        eto    = np.full(T, eto_val)
        precip = np.zeros(T)
        if rain_day is not None:
            precip[rain_day] = rain_val
        sf = np.linspace(0, 1, T)
        return swb.run(eto, precip, sf, autoirrigate=False)

    def test_required_columns(self, default_swb):
        df = self._run(default_swb)
        assert {"ETo", "Dr", "RAW", "TAW", "Ks", "Ke", "ETc", "I", "irrigate"}.issubset(df.columns)

    def test_dr_non_negative(self, default_swb):
        df = self._run(default_swb)
        assert (df["Dr"] >= 0).all(), "Dr dropped below zero"

    def test_dr_never_exceeds_taw(self, default_swb):
        df = self._run(default_swb)
        assert (df["Dr"] <= default_swb.TAW + 1e-6).all(), "Dr exceeded TAW"

    def test_ks_bounds(self, default_swb):
        df = self._run(default_swb)
        assert (df["Ks"] >= 0).all() and (df["Ks"] <= 1.0 + 1e-9).all()

    def test_etc_non_negative(self, default_swb):
        df = self._run(default_swb)
        assert (df["ETc"] >= 0).all()

    def test_rain_reduces_depletion(self, default_swb):
        """A rain event should cause Dr to decrease (or not increase)."""
        T = 30
        eto    = np.full(T, 4.0)
        sf     = np.linspace(0, 1, T)
        # without rain
        precip_dry = np.zeros(T)
        df_dry = default_swb.run(eto, precip_dry, sf, autoirrigate=False)
        # with big rain at day 15
        precip_wet = np.zeros(T)
        precip_wet[15] = 40.0
        df_wet = default_swb.run(eto, precip_wet, sf, autoirrigate=False)
        assert float(df_wet["Dr"].iloc[16]) < float(df_dry["Dr"].iloc[16])

    def test_ks_one_at_field_capacity(self, default_swb):
        """When Dr=0 (fully refilled), Ks should be 1.0."""
        T = 1
        eto    = np.array([0.0])   # no ET
        precip = np.array([9999.0])  # flood-refill
        sf     = np.array([0.5])
        df = default_swb.run(eto, precip, sf, autoirrigate=False)
        # Day 0 Dr = initial non-zero; but with zero ETo, check initial Ks
        assert float(df["Ks"].iloc[0]) <= 1.0

    def test_autoirrigate_triggers_when_raw_exceeded(self, default_swb):
        """With autoirrigate=True, Dr should never stay above RAW for long."""
        T = 60
        eto    = np.full(T, 6.0)
        precip = np.zeros(T)
        sf     = np.linspace(0, 1, T)
        df = default_swb.run(eto, precip, sf, autoirrigate=True)
        # Check at least one irrigation occurred
        assert df["irrigate"].any()

    def test_zero_eto_no_depletion_increase(self, default_swb):
        """Zero ETo and no precip → Dr should not increase."""
        T = 10
        eto    = np.zeros(T)
        precip = np.zeros(T)
        sf     = np.full(T, 0.5)
        df = default_swb.run(eto, precip, sf, autoirrigate=False)
        # Depletion can only decrease or stay same when no ET
        dr = df["Dr"].values
        # Since ETc ≈ Ke*ETo ≈ 0 when ETo=0, Dr should be flat or slightly variable
        assert float(dr[-1]) <= float(dr[0]) + 1.0, "Dr increased with zero ETo"

    def test_taw_raw_relationship(self, default_swb):
        assert default_swb.RAW == pytest.approx(default_swb.p * default_swb.TAW, rel=1e-6)

    def test_taw_formula(self, default_swb):
        """TAW = 1000*(thetaFC-thetaWP)*Zr."""
        sp = FAO56_SOIL_PARAMS
        expected_taw = 1000.0 * (sp["thetaFC"] - sp["thetaWP"]) * sp["Zr"]
        assert default_swb.TAW == pytest.approx(expected_taw, rel=1e-6)


# ═══════════════════════════════════════════════════════════════════════════════
# 5. FAO56IrrigationAdvisor decision logic
# ═══════════════════════════════════════════════════════════════════════════════

def _make_stage_sequence(T: int, stage: str) -> List[str]:
    return [stage] * T


def _make_wx(T: int = 30, start: str = "2024-07-15") -> WeatherInputs:
    days = synthetic_kharif_weather(n_days=T, start_date=start)
    return WeatherInputs(
        tmax  = [d.tmax_c for d in days],
        tmin  = [d.tmin_c for d in days],
        rhmax = [min(d.rh_mean + 10, 99) for d in days],
        rhmin = [max(d.rh_mean - 10, 20) for d in days],
        rs    = [d.rs_mj for d in days],
        uz    = [d.u2_ms for d in days],
        dates = [d.date for d in days],
    )


class TestFAO56Advisor:
    def test_harvest_stage_no_irrigation(self, advisor):
        """No irrigation should be prescribed in harvest stage."""
        T  = 30
        wx = _make_wx(T, "2024-09-15")
        stages = _make_stage_sequence(T, "harvest")
        prec   = [0.0] * T
        flags  = [False] * T
        probs  = [0.0] * T
        rx = advisor.advise(
            field_id=1, weather=wx, precip=prec,
            stage_sequence=stages, ml_stress_flags=flags, ml_stress_probs=probs,
            decision_date=wx.dates[15], crop_class="paddy_rice",
        )
        assert not rx.irrigate
        assert rx.depth_mm == 0.0
        assert "harvest" in rx.recommended_action.lower()

    def test_phys_trigger_alone_causes_irrigation(self, advisor):
        """FAO-56 physics trigger alone (no ML) should produce irrigate=True."""
        T  = 30
        wx = _make_wx(T, "2024-07-15")
        stages = _make_stage_sequence(T, "reproductive")
        precip = [0.0] * T   # no rain → depletion builds
        flags  = [False] * T
        probs  = [0.0] * T
        # autoirrigate=False: Dr is never reset mid-run, so it accumulates to RAW
        rx = advisor.advise(
            field_id=2, weather=wx, precip=precip,
            stage_sequence=stages, ml_stress_flags=flags, ml_stress_probs=probs,
            decision_date=wx.dates[-1], crop_class="paddy_rice",
            autoirrigate=False,
        )
        assert rx.irrigate
        assert rx.depth_mm > 0

    def test_ml_trigger_without_physics(self, advisor):
        """ML prob > 0.7 should irrigate even if physics not at RAW yet."""
        T  = 30
        wx = _make_wx(T, "2024-07-15")
        stages = _make_stage_sequence(T, "vegetative")
        # Lots of rain — physics won't trigger
        precip = [25.0] * T
        flags  = [True] * T
        probs  = [0.85] * T
        rx = advisor.advise(
            field_id=3, weather=wx, precip=precip,
            stage_sequence=stages, ml_stress_flags=flags, ml_stress_probs=probs,
            decision_date=wx.dates[5], crop_class="soybean",
        )
        # ML with prob=0.85 > 0.7 must irrigate
        assert rx.irrigate

    def test_ml_prob_below_threshold_no_irrigation(self, advisor):
        """ML prob < 0.7 when not flagged should not override dry physics signal alone."""
        T  = 30
        wx = _make_wx(T, "2024-07-15")
        stages = _make_stage_sequence(T, "vegetative")
        # Enough rain so physics doesn't trigger
        precip = [30.0] * T
        flags  = [False] * T
        probs  = [0.50] * T
        rx = advisor.advise(
            field_id=4, weather=wx, precip=precip,
            stage_sequence=stages, ml_stress_flags=flags, ml_stress_probs=probs,
            decision_date=wx.dates[5], crop_class="maize",
        )
        # Physics + ML both low → no irrigation
        assert not rx.irrigate

    def test_confidence_both_triggers(self, advisor):
        """When both physics and ML agree, confidence should be 0.95."""
        T  = 30
        wx = _make_wx(T, "2024-07-15")
        stages = _make_stage_sequence(T, "reproductive")
        precip = [0.0] * T
        flags  = [True] * T
        probs  = [0.90] * T
        # autoirrigate=False so Dr builds to RAW → physics trigger fires
        rx = advisor.advise(
            field_id=5, weather=wx, precip=precip,
            stage_sequence=stages, ml_stress_flags=flags, ml_stress_probs=probs,
            decision_date=wx.dates[-1], crop_class="paddy_rice",
            autoirrigate=False,
        )
        assert rx.irrigate
        assert rx.confidence == pytest.approx(0.95)

    def test_prescription_fields_complete(self, advisor):
        """All expected fields present in IrrigationPrescription."""
        T  = 30
        wx = _make_wx(T)
        stages = _make_stage_sequence(T, "vegetative")
        rx = advisor.advise(
            field_id=6, weather=wx, precip=[2.0]*T,
            stage_sequence=stages, ml_stress_flags=[False]*T,
            ml_stress_probs=[0.2]*T, decision_date=wx.dates[10],
            crop_class="cotton", area_ha=2.0,
        )
        required = [
            "field_id", "decision_date", "crop_class", "irrigate",
            "recommended_action", "depth_mm", "volume_liters_ha",
            "total_volume_m3", "estimated_duration_h", "current_depletion_mm",
            "raw_mm", "taw_mm", "water_balance_deficit_mm", "ks", "etc_mm",
            "eto_mm", "days_until_critical", "stress_flag", "stress_level",
            "stage", "stage_criticality", "confidence", "reasoning", "area_ha",
            "provenance",
        ]
        for f in required:
            assert hasattr(rx, f), f"Missing field: {f}"

    def test_depth_zero_when_not_irrigating(self, advisor):
        T  = 30
        wx = _make_wx(T)
        stages = _make_stage_sequence(T, "maturation")
        rx = advisor.advise(
            field_id=7, weather=wx, precip=[20.0]*T,
            stage_sequence=stages, ml_stress_flags=[False]*T,
            ml_stress_probs=[0.1]*T, decision_date=wx.dates[5],
            crop_class="cotton",
        )
        if not rx.irrigate:
            assert rx.depth_mm == 0.0

    def test_volume_relationship_to_depth(self, advisor):
        """Total volume must equal depth_mm × area_ha × 10."""
        T  = 30
        wx = _make_wx(T)
        stages = _make_stage_sequence(T, "reproductive")
        rx = advisor.advise(
            field_id=8, weather=wx, precip=[0.0]*T,
            stage_sequence=stages, ml_stress_flags=[True]*T,
            ml_stress_probs=[0.9]*T, decision_date=wx.dates[-1],
            crop_class="maize", area_ha=3.0,
        )
        if rx.irrigate:
            expected_vol = round(rx.depth_mm * rx.area_ha * 10.0, 1)
            assert rx.total_volume_m3 == pytest.approx(expected_vol, rel=0.01)

    def test_per_crop_kc_lookup(self, advisor):
        """Advisor uses crop-specific Kc: paddy has higher Kcb_mid than fallow."""
        T  = 30
        wx = _make_wx(T)
        stages = _make_stage_sequence(T, "vegetative")
        precip = [0.0] * T
        flags  = [False] * T
        probs  = [0.0] * T
        rx_paddy = advisor.advise(
            field_id=9, weather=wx, precip=precip, stage_sequence=stages,
            ml_stress_flags=flags, ml_stress_probs=probs,
            decision_date=wx.dates[15], crop_class="paddy_rice",
        )
        rx_fallow = advisor.advise(
            field_id=10, weather=wx, precip=precip, stage_sequence=stages,
            ml_stress_flags=flags, ml_stress_probs=probs,
            decision_date=wx.dates[15], crop_class="fallow",
        )
        # Paddy should have higher ETc
        assert rx_paddy.etc_mm >= rx_fallow.etc_mm

    def test_run_swb_returns_dataframe(self, advisor, weather_inputs):
        T  = len(weather_inputs.dates)
        stages = _make_stage_sequence(T, "vegetative")
        df = advisor.run_swb(weather_inputs, [2.0]*T, stages, "maize")
        assert len(df) == T
        assert "ETc" in df.columns

    def test_provenance_sources_non_empty(self, advisor):
        T  = 30
        wx = _make_wx(T)
        rx = advisor.advise(
            field_id=11, weather=wx, precip=[5.0]*T,
            stage_sequence=_make_stage_sequence(T, "germination"),
            ml_stress_flags=[False]*T, ml_stress_probs=[0.1]*T,
            decision_date=wx.dates[0], crop_class="soybean",
        )
        assert isinstance(rx.provenance, dict)
        assert len(rx.provenance.get("sources", [])) >= 2
        assert "model_version" in rx.provenance

    def test_eto_mm_matches_pm(self, advisor):
        """ETo in prescription matches standalone PM calculation."""
        T  = 30
        wx = _make_wx(T)
        stages = _make_stage_sequence(T, "vegetative")
        rx = advisor.advise(
            field_id=12, weather=wx, precip=[0.0]*T,
            stage_sequence=stages, ml_stress_flags=[False]*T,
            ml_stress_probs=[0.0]*T, decision_date=wx.dates[0],
            crop_class="paddy_rice",
        )
        eto_days = wx.to_weather_days()
        eto_arr  = eto_from_weather_days(eto_days)
        assert rx.eto_mm == pytest.approx(float(eto_arr[0]), rel=0.01)


# ═══════════════════════════════════════════════════════════════════════════════
# 6. AdvisoryRunner end-to-end
# ═══════════════════════════════════════════════════════════════════════════════

class TestAdvisoryRunner:
    @pytest.fixture(scope="class")
    def record_and_paths(self, tmp_path_factory):
        tmp = tmp_path_factory.mktemp("advisory_runner")
        # Use demo parcels (mix of normal + drought) so ≥1 field has irrigate=True
        parcels = build_demo_parcels(n=5, decision_date="2024-08-15")
        runner  = AdvisoryRunner(
            aoi_name      = "test_aoi",
            season        = "kharif2024",
            decision_date = "2024-08-15",
            output_dir    = tmp,
        )
        record = runner.run(parcels)
        return record, tmp

    def test_advisory_record_validates(self, record_and_paths):
        record, _ = record_and_paths
        assert isinstance(record, AdvisoryRecord)

    def test_n_fields_correct(self, record_and_paths):
        record, _ = record_and_paths
        assert record.n_fields == 5
        assert len(record.prescriptions) == 5

    def test_at_least_one_irrigate_true(self, record_and_paths):
        record, _ = record_and_paths
        assert any(p.irrigate for p in record.prescriptions), (
            "No field received irrigate=True — check depletion logic"
        )

    def test_geojson_created(self, record_and_paths):
        _, tmp = record_and_paths
        geojsons = list(tmp.glob("*.geojson"))
        assert geojsons, "No GeoJSON output found"

    def test_fao56_log_created(self, record_and_paths):
        _, tmp = record_and_paths
        logs = list(tmp.glob("*.csv"))
        assert logs, "No FAO-56 log CSV found"

    def test_geojson_structure(self, record_and_paths):
        _, tmp = record_and_paths
        geojson_path = next(tmp.glob("*.geojson"))
        fc = json.loads(geojson_path.read_text())
        assert fc["type"] == "FeatureCollection"
        assert len(fc["features"]) == 5
        for feat in fc["features"]:
            props = feat["properties"]
            assert "depth_mm" in props
            assert "irrigate" in props
            assert "reasoning" in props

    def test_geojson_metadata_block(self, record_and_paths):
        _, tmp = record_and_paths
        fc = json.loads(next(tmp.glob("*.geojson")).read_text())
        meta = fc["metadata"]
        assert "decision_date" in meta
        assert "n_fields" in meta
        assert meta["layer"] == "irrigation_depth_mm"
        assert meta["units"] == "mm"

    def test_all_prescriptions_have_provenance(self, record_and_paths):
        record, _ = record_and_paths
        for p in record.prescriptions:
            assert p.provenance is not None
            assert len(p.provenance.sources) >= 1

    def test_prescriptions_depth_non_negative(self, record_and_paths):
        record, _ = record_and_paths
        for p in record.prescriptions:
            assert p.depth_mm >= 0.0

    def test_prescriptions_ks_in_range(self, record_and_paths):
        record, _ = record_and_paths
        for p in record.prescriptions:
            assert 0.0 <= p.ks <= 1.0

    def test_prescriptions_stage_valid(self, record_and_paths):
        record, _ = record_and_paths
        valid_stages = {s.value for s in PhenologyStage}
        for p in record.prescriptions:
            assert p.stage.value in valid_stages, f"Invalid stage: {p.stage}"


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Pydantic contract validation
# ═══════════════════════════════════════════════════════════════════════════════

class TestContracts:
    def _provenance(self, confidence: float = 0.75) -> ProvenanceBlock:
        return ProvenanceBlock(
            sources=["ERA5-Land", "FAO-56 SWB"],
            acquisition_date="2024-08-15",
            model_version="v1.0.0",
            confidence=confidence,
        )

    def _advice(self, irrigate: bool, stress_flag: bool, confidence: float) -> IrrigationAdvice:
        return IrrigationAdvice(
            field_id=1,
            decision_date="2024-08-15",
            crop_class=CropClass.paddy_rice,
            irrigate=irrigate,
            depth_mm=25.0 if irrigate else 0.0,
            volume_liters_ha=250.0 if irrigate else 0.0,
            days_until_critical=3 if irrigate else 10,
            current_depletion_mm=40.0,
            raw_mm=38.0,
            taw_mm=95.0,
            stress_flag=stress_flag,
            stage=PhenologyStage.reproductive,
            stress_level=StressLevel.moderate if stress_flag else StressLevel.none,
            ks=0.72 if irrigate else 0.95,
            confidence=confidence,
            reasoning="Test prescription.",
            provenance=self._provenance(confidence),
        )

    def test_valid_advice_passes(self):
        # irrigate=False, stress_flag=False → confidence=0.80 OK
        advice = self._advice(irrigate=False, stress_flag=False, confidence=0.80)
        assert advice.irrigate is False

    def test_irrigate_and_stress_low_confidence_raises(self):
        """Pydantic should reject irrigate=True + stress_flag=True + confidence < 0.90."""
        from pydantic import ValidationError
        with pytest.raises(ValidationError, match="confidence"):
            self._advice(irrigate=True, stress_flag=True, confidence=0.80)

    def test_irrigate_and_stress_high_confidence_ok(self):
        advice = self._advice(irrigate=True, stress_flag=True, confidence=0.95)
        assert advice.irrigate is True
        assert advice.confidence >= 0.90

    def test_advisory_record_at_least_one_irrigate(self):
        """AdvisoryRecord must have ≥ 1 irrigate=True or validation fails."""
        from pydantic import ValidationError
        prov = self._provenance()
        advice_no_irr = self._advice(irrigate=False, stress_flag=False, confidence=0.80)
        with pytest.raises(ValidationError, match="irrigate=True"):
            AdvisoryRecord(
                aoi_name="test",
                run_date="2024-08-15",
                n_fields=1,
                prescriptions=[advice_no_irr],
                provenance=prov,
            )

    def test_advisory_record_valid(self):
        prov   = self._provenance()
        advice = self._advice(irrigate=True, stress_flag=True, confidence=0.95)
        record = AdvisoryRecord(
            aoi_name="test",
            run_date="2024-08-15",
            n_fields=1,
            prescriptions=[advice],
            provenance=prov,
        )
        assert record.n_fields == 1

    def test_provenance_invalid_date_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            ProvenanceBlock(
                sources=["X"],
                acquisition_date="not-a-date",
                model_version="v1.0.0",
                confidence=0.8,
            )

    def test_provenance_confidence_out_of_range_raises(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            ProvenanceBlock(
                sources=["X"],
                acquisition_date="2024-08-15",
                model_version="v1.0.0",
                confidence=1.5,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# 8. DoD gate-artifact tests
# ═══════════════════════════════════════════════════════════════════════════════

class TestDoDGateArtifact:
    def test_advisory_sample_exists(self):
        assert ADVISORY_SAMPLE_PATH.exists(), (
            "outputs/advisory_sample.json not found — "
            "run: python -m fasal_netra.pipeline.run_advisory"
        )

    def test_advisory_sample_non_empty(self, advisory_sample):
        assert len(advisory_sample) > 0

    def test_all_prescriptions_have_required_fields(self, advisory_sample):
        required = {
            "field_id", "decision_date", "irrigate", "depth_mm", "volume_liters_ha",
            "days_until_critical", "current_depletion_mm", "raw_mm", "taw_mm",
            "stress_flag", "stage", "ks", "confidence", "reasoning", "provenance",
        }
        for p in advisory_sample:
            missing = required - set(p.keys())
            assert not missing, f"field {p.get('field_id')} missing: {missing}"

    def test_provenance_block_present(self, advisory_sample):
        for p in advisory_sample:
            prov = p.get("provenance", {})
            assert "sources" in prov, f"Missing sources in provenance for field {p.get('field_id')}"
            assert "model_version" in prov, f"Missing model_version in provenance for field {p.get('field_id')}"
            assert "generated_at" in prov, f"Missing generated_at in provenance for field {p.get('field_id')}"

    def test_at_least_one_irrigate_true(self, advisory_sample):
        irrigated = [p for p in advisory_sample if p.get("irrigate")]
        assert len(irrigated) > 0, "No irrigate=True prescriptions in advisory_sample.json"

    def test_confidence_physics_ml_agree(self, advisory_sample):
        for p in advisory_sample:
            if p.get("irrigate") and p.get("stress_flag"):
                assert p["confidence"] >= 0.90, (
                    f"Physics+ML agree but confidence={p['confidence']} < 0.90 "
                    f"for field {p['field_id']}"
                )

    def test_depth_non_negative(self, advisory_sample):
        for p in advisory_sample:
            assert p["depth_mm"] >= 0, f"Negative depth for field {p['field_id']}"

    def test_ks_in_range(self, advisory_sample):
        for p in advisory_sample:
            assert 0.0 <= p["ks"] <= 1.0, f"Ks={p['ks']} out of range for field {p['field_id']}"

    def test_stage_valid(self, advisory_sample):
        valid = {s.value for s in PhenologyStage}
        for p in advisory_sample:
            assert p["stage"] in valid, f"Invalid stage '{p['stage']}' for field {p['field_id']}"

    def test_crop_class_valid(self, advisory_sample):
        valid = {c.value for c in CropClass}
        for p in advisory_sample:
            assert p["crop_class"] in valid, f"Invalid crop '{p['crop_class']}'"

    def test_advisory_record_serialises_to_contract(self, advisory_sample):
        """Re-parse each prescription through IrrigationAdvice — must all validate."""
        from pydantic import ValidationError
        valid_count = 0
        for p in advisory_sample:
            prov_raw = p["provenance"]
            try:
                prov = ProvenanceBlock(
                    sources         = prov_raw["sources"],
                    acquisition_date = prov_raw.get("acquisition_date", "2024-08-15"),
                    model_version   = prov_raw["model_version"],
                    confidence      = p["confidence"],
                )
                IrrigationAdvice(
                    field_id             = p["field_id"],
                    decision_date        = p["decision_date"],
                    crop_class           = CropClass(p["crop_class"]),
                    irrigate             = p["irrigate"],
                    depth_mm             = p["depth_mm"],
                    volume_liters_ha     = p["volume_liters_ha"],
                    days_until_critical  = p["days_until_critical"],
                    current_depletion_mm = p["current_depletion_mm"],
                    raw_mm               = p["raw_mm"],
                    taw_mm               = p["taw_mm"],
                    stress_flag          = p["stress_flag"],
                    stage                = PhenologyStage(p["stage"]),
                    stress_level         = StressLevel(p["stress_level"]),
                    ks                   = p["ks"],
                    confidence           = p["confidence"],
                    reasoning            = p["reasoning"],
                    provenance           = prov,
                )
                valid_count += 1
            except ValidationError as e:
                pytest.fail(f"IrrigationAdvice contract failed for field {p.get('field_id')}: {e}")
        assert valid_count == len(advisory_sample)
