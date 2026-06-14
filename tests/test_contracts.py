"""
Phase 0 DoD tests — contract validation.
These tests run without any data — pure Pydantic v2 schema validation.
Mark: unit (fast, always run in CI).

Run: pytest tests/test_contracts.py -v -m unit
"""
import pytest
from datetime import date
from core.contracts import (
    ProvenanceBlock,
    ARCManifest,
    LabelSet,
    ModelCard,
    SpatialCVMetrics,
    SpatialCVReport,
    AdvisoryRecord,
    FieldPrediction,
    IrrigationAdvice,
    CropClass,
    PhenologyStage,
    StressLevel,
    LabelSource,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def prov() -> ProvenanceBlock:
    return ProvenanceBlock(
        sources=["Sentinel-2 L2A (Copernicus)", "Sentinel-1 GRD (Copernicus)"],
        acquisition_date="2024-06-01",
        model_version="v1.0.0",
        confidence=0.92,
    )


# ── ProvenanceBlock ───────────────────────────────────────────────────────────

class TestProvenanceBlock:
    def test_valid(self, prov):
        assert prov.confidence == 0.92
        assert len(prov.sources) == 2

    def test_confidence_bounds(self):
        with pytest.raises(Exception):
            ProvenanceBlock(
                sources=["x"], acquisition_date="2024-01-01",
                model_version="v1.0.0", confidence=1.5,
            )

    def test_invalid_date(self):
        with pytest.raises(Exception):
            ProvenanceBlock(
                sources=["x"], acquisition_date="not-a-date",
                model_version="v1.0.0", confidence=0.5,
            )

    def test_invalid_version(self):
        with pytest.raises(Exception):
            ProvenanceBlock(
                sources=["x"], acquisition_date="2024-01-01",
                model_version="1.0",   # missing 'v' prefix or patch
                confidence=0.5,
            )

    def test_empty_sources(self):
        with pytest.raises(Exception):
            ProvenanceBlock(
                sources=[], acquisition_date="2024-01-01",
                model_version="v1.0.0", confidence=0.5,
            )

    def test_generated_at_auto(self, prov):
        assert "T" in prov.generated_at   # ISO 8601 format


# ── ARCManifest ───────────────────────────────────────────────────────────────

class TestARCManifest:
    VALID_VARIABLES = [
        "B02","B03","B04","B05","B06","B07","B08","B8A","B11","B12",
        "NDVI","NDWI","LSWI","EVI","NDRE","LAI_proxy",
        "VV","VH","VV_VH_ratio","RVI",
    ]

    def test_missing_required_variable(self, prov, tmp_path):
        zarr = tmp_path / "test.zarr"
        zarr.mkdir()
        incomplete_vars = self.VALID_VARIABLES[:-1]  # drop RVI
        with pytest.raises(Exception, match="RVI"):
            ARCManifest(
                zarr_path=str(zarr),
                aoi_name="test",
                bbox=(77.95, 18.55, 78.45, 18.90),
                date_range=("2024-06-01", "2024-10-31"),
                n_timesteps=15,
                variables=incomplete_vars,
                provenance=prov,
            )

    def test_zarr_not_exist(self, prov):
        with pytest.raises(Exception, match="not found"):
            ARCManifest(
                zarr_path="/nonexistent/path.zarr",
                aoi_name="test",
                bbox=(77.95, 18.55, 78.45, 18.90),
                date_range=("2024-06-01", "2024-10-31"),
                n_timesteps=15,
                variables=self.VALID_VARIABLES,
                provenance=prov,
            )

    def test_valid(self, prov, tmp_path):
        zarr = tmp_path / "test.zarr"
        zarr.mkdir()
        manifest = ARCManifest(
            zarr_path=str(zarr),
            aoi_name="nizamabad_kharif2024",
            bbox=(77.95, 18.55, 78.45, 18.90),
            date_range=("2024-06-01", "2024-10-31"),
            n_timesteps=15,
            variables=self.VALID_VARIABLES,
            cloud_masked_steps=[3, 7, 11],
            provenance=prov,
        )
        assert manifest.n_timesteps == 15
        assert len(manifest.cloud_masked_steps) == 3
        assert manifest.crs == "EPSG:32643"


# ── LabelSet ──────────────────────────────────────────────────────────────────

class TestLabelSet:
    def test_insufficient_labels_fails(self, prov):
        with pytest.raises(Exception, match="Insufficient labels"):
            LabelSet(
                gpkg_path="/data/fields.gpkg",
                calendar_path="/data/calendar.csv",
                stress_path="/data/stress.csv",
                n_fields=50,
                n_stress_events=10,
                fields_per_class={"paddy_rice": 10, "cotton": 5, "maize": 3, "soybean": 2},
                provenance=prov,
            )

    def test_sufficient_labels_passes(self, prov):
        ls = LabelSet(
            gpkg_path="/data/fields.gpkg",
            calendar_path="/data/calendar.csv",
            stress_path="/data/stress.csv",
            n_fields=200,
            n_stress_events=60,
            fields_per_class={
                "paddy_rice": 50, "cotton": 40, "maize": 35, "soybean": 30,
                "fallow": 25, "non_agricultural": 20,
            },
            provenance=prov,
        )
        assert ls.n_fields == 200


# ── SpatialCVReport invariants ────────────────────────────────────────────────

class TestSpatialCVReportInvariants:
    def _base_report(self, prov, **overrides):
        defaults = dict(
            aoi="nizamabad_kharif2024",
            season="Kharif 2024",
            n_folds=5,
            buffer_m=500.0,
            total_fields=180,
            generated_at="2024-10-15T12:00:00Z",
            crop_classifier={
                "macro_f1_mean": 0.80,
                "macro_f1_std": 0.03,
                "oa_mean": 0.85,
                "per_class_f1": {},
            },
            phenology={
                "stage_accuracy_mean": 0.78,
                "stage_accuracy_std": 0.04,
                "backward_transitions_total": 0,
                "per_stage_accuracy": {},
            },
            stress_detector={
                "precision_mean": 0.75,
                "recall_mean": 0.65,
                "f1_mean": 0.70,
                "false_positive_rate_maturation": 0.03,
                "rule_only_f1": 0.60,
                "rule_plus_mlp_f1": 0.70,
            },
            provenance=prov,
        )
        defaults.update(overrides)
        return defaults

    def test_all_invariants_pass(self, prov):
        report = SpatialCVReport(**self._base_report(prov))
        assert report.crop_classifier["macro_f1_mean"] == 0.80

    def test_inv1_low_f1_fails(self, prov):
        kwargs = self._base_report(prov)
        kwargs["crop_classifier"]["macro_f1_mean"] = 0.70
        with pytest.raises(Exception, match="INV-1"):
            SpatialCVReport(**kwargs)

    def test_inv2_backward_transitions_fails(self, prov):
        kwargs = self._base_report(prov)
        kwargs["phenology"]["backward_transitions_total"] = 3
        with pytest.raises(Exception, match="INV-2"):
            SpatialCVReport(**kwargs)

    def test_inv3_maturation_fpr_fails(self, prov):
        kwargs = self._base_report(prov)
        kwargs["stress_detector"]["false_positive_rate_maturation"] = 0.08
        with pytest.raises(Exception, match="INV-3"):
            SpatialCVReport(**kwargs)

    def test_inv4_mlp_not_better_fails(self, prov):
        kwargs = self._base_report(prov)
        kwargs["stress_detector"]["rule_plus_mlp_f1"] = 0.55
        kwargs["stress_detector"]["rule_only_f1"] = 0.60
        with pytest.raises(Exception, match="INV-4"):
            SpatialCVReport(**kwargs)


# ── FieldPrediction monotonicity ──────────────────────────────────────────────

class TestFieldPrediction:
    def _base_pred(self, prov):
        T = 5
        return dict(
            field_id=1,
            crop_class=CropClass.paddy_rice,
            mandal="Nizamabad",
            dates=["2024-06-01", "2024-06-11", "2024-06-21", "2024-07-01", "2024-07-11"],
            stages=[PhenologyStage.germination, PhenologyStage.vegetative,
                    PhenologyStage.vegetative, PhenologyStage.reproductive, PhenologyStage.maturation],
            stage_indices=[0, 1, 1, 2, 3],
            transitions=[1, 0, 1, 1],
            lswi_z=[0.1, -0.2, -0.5, -1.0, -1.8],
            ndwi_z=[0.2, -0.1, -0.4, -0.9, -1.5],
            stress_flags=[False, False, False, True, False],
            stress_probs=[0.1, 0.15, 0.2, 0.75, 0.1],
            severity=[0.0, 0.0, 0.0, 1.2, 0.0],
            crop_probs=[0.85, 0.85, 0.85, 0.85, 0.85],
            gate_values=[0.6, 0.7, 0.4, 0.5, 0.6],
            provenance=prov,
        )

    def test_valid_monotonic(self, prov):
        pred = FieldPrediction(**self._base_pred(prov))
        assert pred.field_id == 1

    def test_backward_transition_rejected(self, prov):
        kwargs = self._base_pred(prov)
        kwargs["stage_indices"] = [0, 1, 2, 1, 3]   # step 3→1 is backward
        with pytest.raises(Exception, match="backward stage transition"):
            FieldPrediction(**kwargs)

    def test_mismatched_length_rejected(self, prov):
        kwargs = self._base_pred(prov)
        kwargs["lswi_z"] = [0.1, -0.2]   # wrong length
        with pytest.raises(Exception, match="length"):
            FieldPrediction(**kwargs)


# ── IrrigationAdvice confidence rule ─────────────────────────────────────────

class TestIrrigationAdvice:
    def test_physics_ml_agree_confidence_too_low(self, prov):
        with pytest.raises(Exception, match="confidence"):
            IrrigationAdvice(
                field_id=1,
                decision_date="2024-08-15",
                crop_class=CropClass.paddy_rice,
                irrigate=True,
                depth_mm=45.0,
                volume_liters_ha=450_000.0,
                days_until_critical=0,
                current_depletion_mm=55.0,
                raw_mm=47.5,
                taw_mm=95.0,
                stress_flag=True,   # physics + ML agree
                stage=PhenologyStage.vegetative,
                stress_level=StressLevel.moderate,
                ks=0.72,
                confidence=0.70,   # too low — should be ≥ 0.90
                reasoning="Test.",
                provenance=prov,
            )

    def test_valid_high_confidence(self, prov):
        adv = IrrigationAdvice(
            field_id=1,
            decision_date="2024-08-15",
            crop_class=CropClass.paddy_rice,
            irrigate=True,
            depth_mm=45.0,
            volume_liters_ha=450_000.0,
            days_until_critical=0,
            current_depletion_mm=55.0,
            raw_mm=47.5,
            taw_mm=95.0,
            stress_flag=True,
            stage=PhenologyStage.vegetative,
            stress_level=StressLevel.moderate,
            ks=0.72,
            confidence=0.95,   # correct
            reasoning="Physics+ML agree. Irrigate.",
            provenance=prov,
        )
        assert adv.confidence == 0.95


# ── Enum validation ───────────────────────────────────────────────────────────

class TestEnums:
    def test_phenology_stage_order(self):
        stages = PhenologyStage.order()
        assert stages[0] == PhenologyStage.germination
        assert stages[-1] == PhenologyStage.harvest
        assert len(stages) == 5

    def test_phenology_stage_index(self):
        assert PhenologyStage.germination.index() == 0
        assert PhenologyStage.harvest.index() == 4
        assert PhenologyStage.reproductive.index() == 2

    def test_crop_class_values(self):
        assert CropClass.paddy_rice.value == "paddy_rice"
        assert CropClass.non_agricultural.value == "non_agricultural"

    def test_invalid_crop_class(self):
        with pytest.raises(Exception):
            CropClass("sugarbeet")   # not in CROP_CLASSES
