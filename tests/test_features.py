"""
Phase 3 tests — feature & representation layer.

Unit tests (no ARC / GPU needed):
  pytest tests/test_features.py -v -k "not integration"

Integration tests (require built ARC):
  pytest tests/test_features.py -v -k integration
"""
from __future__ import annotations

import numpy as np
import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Shared fixture — minimal synthetic ARC for unit tests
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def synthetic_arc():
    """8-timestep, 10×10 synthetic ARC dataset."""
    xr = pytest.importorskip("xarray")
    import pandas as pd

    T, H, W = 8, 10, 10
    rng   = np.random.default_rng(0)
    times = pd.date_range("2024-06-01", periods=T, freq="10D")
    y     = np.linspace(18.55, 18.90, H)
    x     = np.linspace(77.95, 78.45, W)

    t = np.linspace(0, np.pi, T)
    ndvi = (0.3 + 0.4 * np.sin(t))[:, None, None] + rng.normal(0, 0.05, (T, H, W))
    vv   = (-15.0 + 5 * np.sin(t))[:, None, None] + rng.normal(0, 1, (T, H, W))

    dvars = {}
    for b in ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]:
        dvars[b] = (["time", "y", "x"], rng.uniform(0.02, 0.35, (T, H, W)).astype(np.float32))
    dvars["NDVI"] = (["time", "y", "x"], ndvi.astype(np.float32))
    for v in ["EVI", "NDWI", "LSWI", "NDRE", "LAI_proxy"]:
        dvars[v] = (["time", "y", "x"], rng.uniform(-0.2, 0.7, (T, H, W)).astype(np.float32))
    dvars["VV"] = (["time", "y", "x"], vv.astype(np.float32))
    dvars["VH"] = (["time", "y", "x"], (vv - 5).astype(np.float32))
    dvars["VV_VH_ratio"] = (["time", "y", "x"], rng.uniform(1.5, 3.0, (T, H, W)).astype(np.float32))
    dvars["RVI"]         = (["time", "y", "x"], rng.uniform(0.1, 0.9, (T, H, W)).astype(np.float32))

    return xr.Dataset(dvars, coords={"time": times, "y": y, "x": x},
                      attrs={"crs": "EPSG:32643"})


# ─────────────────────────────────────────────────────────────────────────────
# Optical index tests
# ─────────────────────────────────────────────────────────────────────────────

class TestOpticalIndices:

    def test_new_indices_added(self, synthetic_arc):
        from fasal_netra.features.optical_indices import compute_optical_indices, NEW_INDICES
        result = compute_optical_indices(synthetic_arc)
        for idx in NEW_INDICES:
            assert idx in result.data_vars, f"Missing index: {idx}"

    def test_ndmi_in_valid_range(self, synthetic_arc):
        from fasal_netra.features.optical_indices import compute_optical_indices
        result = compute_optical_indices(synthetic_arc)
        vals = result["NDMI"].values
        valid = vals[~np.isnan(vals)]
        assert valid.min() >= -1.0 and valid.max() <= 1.0

    def test_msi_non_negative(self, synthetic_arc):
        """MSI = SWIR/NIR should be non-negative."""
        from fasal_netra.features.optical_indices import compute_optical_indices
        result = compute_optical_indices(synthetic_arc)
        vals = result["MSI"].values
        valid = vals[~np.isnan(vals)]
        assert (valid >= 0).all(), "MSI must be ≥ 0"

    def test_existing_vars_preserved(self, synthetic_arc):
        """Original ARC variables must not be overwritten."""
        from fasal_netra.features.optical_indices import compute_optical_indices
        result = compute_optical_indices(synthetic_arc)
        for var in ["NDVI", "EVI", "NDWI", "VV", "VH"]:
            assert var in result.data_vars
        # NDVI values unchanged
        np.testing.assert_array_equal(
            result["NDVI"].values, synthetic_arc["NDVI"].values
        )

    def test_gndvi_different_from_ndvi(self, synthetic_arc):
        from fasal_netra.features.optical_indices import compute_optical_indices
        result = compute_optical_indices(synthetic_arc)
        assert not np.allclose(result["GNDVI"].values, result["NDVI"].values, equal_nan=True)

    def test_nmdi_different_from_ndwi(self, synthetic_arc):
        from fasal_netra.features.optical_indices import compute_optical_indices
        result = compute_optical_indices(synthetic_arc)
        assert not np.allclose(result["NMDI"].values, result["NDWI"].values, equal_nan=True)


# ─────────────────────────────────────────────────────────────────────────────
# SAR feature tests
# ─────────────────────────────────────────────────────────────────────────────

class TestSARFeatures:

    def test_cr_dpdd_added(self, synthetic_arc):
        from fasal_netra.features.sar_features import compute_sar_features
        result = compute_sar_features(synthetic_arc)
        for feat in ["CR", "DPDD", "VV_anomaly_z", "VH_anomaly_z"]:
            assert feat in result.data_vars, f"Missing SAR feature: {feat}"

    def test_anomaly_z_has_zero_mean(self, synthetic_arc):
        """Z-score over the season should have mean ≈ 0."""
        from fasal_netra.features.sar_features import compute_sar_features
        result = compute_sar_features(synthetic_arc)
        vv_z   = result["VV_anomaly_z"].values
        # Mean over time at each pixel should be 0 by construction
        time_mean = np.nanmean(vv_z, axis=0)
        assert np.abs(time_mean).mean() < 0.1, "VV anomaly Z should have ~0 temporal mean"

    def test_dpdd_in_valid_range(self, synthetic_arc):
        from fasal_netra.features.sar_features import compute_sar_features
        result = compute_sar_features(synthetic_arc)
        dpdd = result["DPDD"].values
        valid = dpdd[~np.isnan(dpdd)]
        assert valid.min() >= -1.0 and valid.max() <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Temporal feature tests — double-logistic + harmonic
# ─────────────────────────────────────────────────────────────────────────────

class TestDoubleLogistic:

    @pytest.fixture
    def season_ts(self):
        """Synthetic NDVI seasonal profile (0→peak→0)."""
        t = np.linspace(0, 365, 20)
        y = 0.15 + 0.55 * (1 / (1 + np.exp(-(t - 80) / 15)) - 1 / (1 + np.exp(-(t - 200) / 20)))
        y += np.random.default_rng(0).normal(0, 0.02, len(t))
        return y, t

    def test_returns_6_params(self, season_ts):
        from fasal_netra.features.temporal_features import fit_double_logistic
        y, t = season_ts
        params = fit_double_logistic(y, t)
        assert params.shape == (6,), f"Expected 6 params, got {params.shape}"

    def test_mn_less_than_mx(self, season_ts):
        from fasal_netra.features.temporal_features import fit_double_logistic
        y, t = season_ts
        mn, mx = fit_double_logistic(y, t)[:2]
        assert mn < mx, f"mn={mn:.3f} should be < mx={mx:.3f}"

    def test_s1_before_s3(self, season_ts):
        """SOS (s1) should be earlier in season than EOS (s3)."""
        from fasal_netra.features.temporal_features import fit_double_logistic
        y, t = season_ts
        params = fit_double_logistic(y, t)
        s1, s3 = params[2], params[4]
        assert s1 < s3, f"SOS s1={s1:.1f} should be before EOS s3={s3:.1f}"

    def test_all_nan_returns_nan_params(self):
        from fasal_netra.features.temporal_features import fit_double_logistic
        y = np.full(10, np.nan)
        t = np.linspace(0, 365, 10)
        params = fit_double_logistic(y, t)
        assert np.all(np.isnan(params))

    def test_too_few_valid_returns_nan(self):
        from fasal_netra.features.temporal_features import fit_double_logistic
        y = np.array([0.3, np.nan, np.nan, np.nan, np.nan, np.nan, 0.5, np.nan])
        t = np.linspace(0, 300, 8)
        params = fit_double_logistic(y, t)
        assert np.all(np.isnan(params))


class TestHarmonicFit:

    def test_returns_5_params(self):
        from fasal_netra.features.temporal_features import fit_harmonic
        rng = np.random.default_rng(1)
        t = np.linspace(0, 365, 20)
        y = 0.5 + 0.3 * np.cos(2 * np.pi * t / 365) + rng.normal(0, 0.03, 20)
        params = fit_harmonic(y, t)
        assert params.shape == (5,)

    def test_reconstructs_annual_cycle(self):
        """Harmonic fit should recover the planted annual cycle."""
        from fasal_netra.features.temporal_features import fit_harmonic
        t = np.linspace(0, 365, 36)
        w = 2 * np.pi / 365
        y = 0.4 + 0.25 * np.cos(w * t) + 0.15 * np.sin(w * t)
        params = fit_harmonic(y, t)
        # c0 ≈ 0.4, c1_cos ≈ 0.25, c2_sin ≈ 0.15
        assert abs(params[0] - 0.4) < 0.05
        assert abs(params[1] - 0.25) < 0.05
        assert abs(params[2] - 0.15) < 0.05

    def test_nan_series_returns_nan(self):
        from fasal_netra.features.temporal_features import fit_harmonic
        y = np.full(10, np.nan)
        t = np.linspace(0, 365, 10)
        params = fit_harmonic(y, t)
        assert np.all(np.isnan(params))


class TestTemporalFeatureComputation:

    def test_temporal_vars_added(self, synthetic_arc):
        from fasal_netra.features.temporal_features import compute_temporal_features
        xr = pytest.importorskip("xarray")
        scipy = pytest.importorskip("scipy")
        result, names = compute_temporal_features(synthetic_arc)
        # Should have added stat features for NDVI at minimum
        assert any("NDVI_mean" == n for n in result.data_vars), "NDVI_mean should be in vars"

    def test_feature_names_returned(self, synthetic_arc):
        from fasal_netra.features.temporal_features import compute_temporal_features
        scipy = pytest.importorskip("scipy")
        _, names = compute_temporal_features(synthetic_arc)
        assert len(names) > 0
        assert all(isinstance(n, str) for n in names)

    def test_stats_shape_is_spatial(self, synthetic_arc):
        """Stats features should have dims (y, x) — no time dimension."""
        from fasal_netra.features.temporal_features import compute_temporal_features
        scipy = pytest.importorskip("scipy")
        result, _ = compute_temporal_features(synthetic_arc)
        stat = result["NDVI_mean"]
        assert "time" not in stat.dims, "Temporal stat should have no time dimension"
        assert "y" in stat.dims and "x" in stat.dims


# ─────────────────────────────────────────────────────────────────────────────
# GLCM texture tests
# ─────────────────────────────────────────────────────────────────────────────

class TestGLCMTextures:

    def test_texture_vars_added(self, synthetic_arc):
        from fasal_netra.features.texture_features import compute_glcm_textures
        result = compute_glcm_textures(synthetic_arc)
        # At least one texture var should be present
        texture_vars = [v for v in result.data_vars if "glcm" in v]
        assert len(texture_vars) >= 2, f"Expected texture vars, got {texture_vars}"

    def test_texture_no_time_dim(self, synthetic_arc):
        from fasal_netra.features.texture_features import compute_glcm_textures
        result = compute_glcm_textures(synthetic_arc)
        for var in result.data_vars:
            if "glcm" in var:
                assert "time" not in result[var].dims, f"{var} should have no time dim"

    def test_homogeneity_in_range(self, synthetic_arc):
        """GLCM homogeneity should be in [0, 1]."""
        from fasal_netra.features.texture_features import compute_glcm_textures
        result = compute_glcm_textures(synthetic_arc)
        for var in result.data_vars:
            if "homogeneity" in var:
                vals = result[var].values
                valid = vals[~np.isnan(vals)]
                assert valid.min() >= 0, f"{var} should be ≥ 0"


# ─────────────────────────────────────────────────────────────────────────────
# Parcel aggregator tests
# ─────────────────────────────────────────────────────────────────────────────

class TestParcelAggregator:

    @pytest.fixture
    def enriched_arc(self, synthetic_arc):
        from fasal_netra.features.optical_indices import compute_optical_indices
        from fasal_netra.features.sar_features import compute_sar_features
        return compute_sar_features(compute_optical_indices(synthetic_arc))

    @pytest.fixture
    def fields(self):
        gpd = pytest.importorskip("geopandas")
        from shapely.geometry import box
        import geopandas as gpd2
        polys = [box(77.96 + i * 0.04, 18.56, 77.99 + i * 0.04, 18.59) for i in range(5)]
        return gpd2.GeoDataFrame({
            "field_id":   [1, 2, 3, 4, 5],
            "crop_class": ["paddy_rice", "cotton", "maize", "soybean", "fallow"],
            "geometry":   polys,
        }, crs="EPSG:4326")

    @pytest.fixture
    def aef_da(self, enriched_arc):
        xr = pytest.importorskip("xarray")
        H, W = len(enriched_arc.y), len(enriched_arc.x)
        rng  = np.random.default_rng(7)
        data = rng.normal(0, 1, (H, W, 64)).astype(np.float32)
        return xr.DataArray(data, dims=["y", "x", "embed_dim"],
                            coords={"y": enriched_arc.y, "x": enriched_arc.x,
                                    "embed_dim": np.arange(64)})

    def test_sequence_tensor_shape(self, enriched_arc, fields, aef_da):
        xr = pytest.importorskip("xarray")
        from fasal_netra.features.parcel_aggregator import ParcelAggregator
        agg = ParcelAggregator(enriched_arc, fields, aef_da)
        seq_ds, feat_names = agg.build_sequence_tensor()
        feat_arr = seq_ds["features"]
        n_parcels, n_time, n_feat = feat_arr.shape
        assert n_parcels == 5, f"Expected 5 parcels, got {n_parcels}"
        assert n_time == len(enriched_arc.time)
        assert n_feat == len(feat_names)

    def test_crop_class_coordinate(self, enriched_arc, fields, aef_da):
        xr = pytest.importorskip("xarray")
        from fasal_netra.features.parcel_aggregator import ParcelAggregator
        agg = ParcelAggregator(enriched_arc, fields, aef_da)
        seq_ds, _ = agg.build_sequence_tensor()
        assert "crop_class" in seq_ds.coords

    def test_flat_table_has_field_id(self, enriched_arc, fields, aef_da):
        pd = pytest.importorskip("pandas")
        xr = pytest.importorskip("xarray")
        from fasal_netra.features.temporal_features import compute_temporal_features
        scipy = pytest.importorskip("scipy")
        from fasal_netra.features.parcel_aggregator import ParcelAggregator
        arc_t, t_names = compute_temporal_features(enriched_arc)
        agg    = ParcelAggregator(arc_t, fields, aef_da)
        flat_df = agg.build_flat_table(temporal_feat_names=t_names)
        assert "field_id" in flat_df.columns
        assert "crop_class" in flat_df.columns
        assert len(flat_df) == 5


# ─────────────────────────────────────────────────────────────────────────────
# Feature builder integration test (synthetic data, no GPU)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.integration
class TestFeatureBuilderIntegration:

    def test_build_synthetic(self, tmp_path):
        xr   = pytest.importorskip("xarray")
        pd   = pytest.importorskip("pandas")
        gpd  = pytest.importorskip("geopandas")
        sp   = pytest.importorskip("scipy")
        from fasal_netra.features.feature_builder import FeatureBuilder
        from config.settings import FEATURES_DIR

        builder = FeatureBuilder(
            name="test_synthetic",
            force_rebuild=True,
        )
        # Redirect outputs to tmp dir
        builder.seq_path  = tmp_path / "test_sequence.zarr"
        builder.flat_path = tmp_path / "test_flat.parquet"
        builder.dict_path = tmp_path / "test_feature_dict.json"

        seq_ds, flat_df = builder.build()

        assert builder.seq_path.exists(),  "Sequence Zarr not written"
        assert builder.flat_path.exists(), "Flat Parquet not written"
        assert builder.dict_path.exists(), "Feature dict not written"

        # Shape sanity
        assert seq_ds["features"].ndim == 3, "Sequence tensor should be 3D"
        assert len(flat_df) > 0

        # Feature dict
        feat_dict = builder.load_manifest()
        assert "feature_families" in feat_dict
        assert "uniqueness_hook" in feat_dict
