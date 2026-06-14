# Phase 5 — Stage-Conditioned Stress Detector
**Owner**: A3 (ML) · **Blocked by**: Phase 3 + Phase 4 DoD · **Blocks**: Phase 6, Phase 7

## Goal
Train `StageConditionedStressDetector` using stage predictions from the phenology model as conditioning inputs, and weak stress labels from `stress_events.csv`.

## DoD artifacts
```
trained_models/stress/
├── model.pt
├── model_card.md
└── mlflow_run_id
outputs/stress_eval.json
```

**stress_eval.json schema**:
```json
{
  "precision_mean": 0.0, "precision_std": 0.0,
  "recall_mean": 0.0,    "recall_std": 0.0,
  "f1_mean": 0.0,        "f1_std": 0.0,
  "false_positive_rate_maturation": 0.0,
  "n_folds": 5, "buffer_m": 500
}
```

Validation checklist:
- [ ] Precision > 0.70, Recall > 0.60 on spatial CV
- [ ] `false_positive_rate_maturation` < 0.05 (the core claim: senescence not flagged)
- [ ] Rule-based baseline (z-score only) < MLP-augmented result on F1
- [ ] `pytest tests/test_stress.py -v` all green

## Architecture recap
See `fasal_netra/models/stress_detector.py` — already implemented.

Key classes:
- `StageConditionedStressDetector` — rule + MLP ensemble (already done)
- `StressStratifiedZScore` — per-stage baseline fitter (already done)
- `StressMLP` — lightweight 9-feature MLP (already done)

## Training pipeline

### 5.1 Stress dataset (`fasal_netra/pipeline/stress_dataset.py`)
```python
class StressDataset(torch.utils.data.Dataset):
    """
    Each item: one field, one time step.
    Returns:
      lswi_z, ndwi_z, evi_z, rvi_z : float — stage-stratified z-scores
      stage : int — from trained phenology model
      stress_label : int — 0/1 from stress_events.csv
    """
    def __init__(self, arc_path, labels_path, stress_path, phenology_model, field_ids):
        # 1. Load ARC
        # 2. Load stress_events.csv
        # 3. Run phenology model on all fields → stage sequences
        # 4. Fit StageStratifiedZScore per field on historical LSWI
        # 5. Build flat dataset: one row per (field_id, time_step)
```

### 5.2 Class imbalance handling
Stress events are rare (~5–15% of time steps). Use:
```python
pos_weight = torch.tensor([10.0])  # in BCEWithLogitsLoss
```
Also: oversample stress-positive time steps with `WeightedRandomSampler`.

### 5.3 Training loop (`fasal_netra/pipeline/train_stress.py`)
```python
class StressTrainer(pl.LightningModule):
    def training_step(self, batch, _):
        # Forward: detector.detect(...) → stress_prob
        # Loss: detector.loss(stress_prob, stress_labels, mask)
```

### 5.4 The critical evaluation: maturation FPR
```python
def evaluate_maturation_fpr(model, test_loader):
    """
    False positive rate specifically during MATURATION stage.
    This is the core claim: senescence must NOT be flagged as stress.
    Must be < 5%.
    """
    mat_idx = PHENOLOGY_STAGES.index("maturation")
    fp = 0; total = 0
    for batch in test_loader:
        out = model.detect(...)
        mat_mask = batch["stage"] == mat_idx
        fp    += (out["stress_flag"] & mat_mask & ~batch["stress_label"].bool()).sum()
        total += mat_mask.sum()
    return fp.float() / total.clamp(min=1)
```

### 5.5 SHAP explanations
```python
import shap

# Train a SHAP explainer on the StressMLP
explainer = shap.DeepExplainer(model.mlp, background_data)
shap_values = explainer.shap_values(test_features)
# Save SHAP summary plot to outputs/stress_shap.png
```

### 5.6 Model card
```markdown
# Stress Detector — Model Card
## Core claim
Stage-conditioned thresholds eliminate false irrigation alerts during crop senescence.
## Maturation stage false positive rate: X.X% (target < 5%)
## Metrics (5-fold spatial CV, 500m buffer)
Precision: X.XX ± X.XX
Recall:    X.XX ± X.XX
F1:        X.XX ± X.XX
## Baseline comparison
Rule-only (z-score threshold): F1 = X.XX
Rule + MLP ensemble:           F1 = X.XX
## SHAP feature importance
[insert SHAP beeswarm plot]
Top features: LSWI_z (XX%), stage_onehot (XX%), NDWI_z (XX%)
```

## Paste-ready agent prompt

> You are A3, the ML agent for FASAL-NETRA. This session: Phase 5 — Stress Detector.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase5_stress.md` before writing code.
> Gate-in: Phase 3 DoD (`trained_models/crop_classifier/model.pt`) and Phase 4 DoD (`trained_models/phenology/model.pt`) must exist.
>
> Tasks:
> 1. Implement `fasal_netra/pipeline/stress_dataset.py`.
> 2. Implement `fasal_netra/pipeline/train_stress.py` with pos_weight=10 for class imbalance.
> 3. Run spatial CV. Compute `false_positive_rate_maturation` — must be < 0.05.
> 4. Generate SHAP explanations → `outputs/stress_shap.png`.
> 5. Save `trained_models/stress/model.pt` + `model_card.md` + `outputs/stress_eval.json`.
>
> Do NOT modify `fasal_netra/models/stress_detector.py`.
> Write `echo "Phase 5 DoD met: $(date -u)" >> docs/status.md` when complete.
