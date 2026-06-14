# Phase 6 — Spatial Cross-Validation Report
**Owner**: A3 (ML) · **Blocked by**: Phase 3 + Phase 4 + Phase 5 DoD · **Blocks**: Phase 8

## Goal
Produce a single consolidated spatial CV report covering all three models. This is the evidence document that proves FASAL-NETRA's results are not inflated by spatial autocorrelation.

## DoD artifact
```
outputs/spatial_cv_report.json
```

**Full schema**:
```json
{
  "metadata": {
    "aoi": "nizamabad_kharif2024",
    "season": "Kharif 2024",
    "n_folds": 5,
    "buffer_m": 500,
    "generated_at": "ISO datetime",
    "total_fields": 0,
    "fields_per_class": {}
  },
  "crop_classifier": {
    "macro_f1_mean": 0.0,
    "macro_f1_std": 0.0,
    "oa_mean": 0.0,
    "oa_std": 0.0,
    "per_class_f1": {
      "paddy_rice": {"mean": 0.0, "std": 0.0},
      "cotton":     {"mean": 0.0, "std": 0.0},
      "maize":      {"mean": 0.0, "std": 0.0},
      "soybean":    {"mean": 0.0, "std": 0.0},
      "fallow":     {"mean": 0.0, "std": 0.0}
    },
    "gate_values": {
      "cloud_steps_mean": 0.0,
      "clear_steps_mean": 0.0
    }
  },
  "phenology": {
    "stage_accuracy_mean": 0.0,
    "stage_accuracy_std": 0.0,
    "backward_transitions_total": 0,
    "per_stage_accuracy": {
      "germination":   {"mean": 0.0, "std": 0.0},
      "vegetative":    {"mean": 0.0, "std": 0.0},
      "reproductive":  {"mean": 0.0, "std": 0.0},
      "maturation":    {"mean": 0.0, "std": 0.0},
      "harvest":       {"mean": 0.0, "std": 0.0}
    }
  },
  "stress_detector": {
    "precision_mean": 0.0, "precision_std": 0.0,
    "recall_mean": 0.0,    "recall_std": 0.0,
    "f1_mean": 0.0,        "f1_std": 0.0,
    "false_positive_rate_maturation": 0.0,
    "rule_only_f1": 0.0,
    "rule_plus_mlp_f1": 0.0
  }
}
```

## Key invariants (tests will check these)
1. `crop_classifier.macro_f1_mean > 0.75`
2. `phenology.backward_transitions_total == 0`
3. `stress_detector.false_positive_rate_maturation < 0.05`
4. `stress_detector.rule_plus_mlp_f1 > stress_detector.rule_only_f1`

## Paste-ready agent prompt

> You are A3, the ML agent for FASAL-NETRA. This session: Phase 6 — Spatial CV Report.
>
> All three model checkpoints must exist (Phases 3, 4, 5 DoD met).
> Consolidate all spatial CV metrics into `outputs/spatial_cv_report.json` with the full schema in `docs/phases/phase6_spatial_cv.md`.
> Verify all four invariants programmatically — if any fail, do NOT declare DoD met. Instead, create `docs/blockers/phase6_<date>.md` describing which metric failed and what needs to change.
> Write `echo "Phase 6 DoD met: $(date -u)" >> docs/status.md` only when all invariants pass.
