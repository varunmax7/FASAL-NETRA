# Phase 4 — CRF Phenology Estimator
**Owner**: A3 (ML) · **Blocked by**: Phase 1 + Phase 2 DoD · **Blocks**: Phase 5, Phase 6

## Goal
Train `CRFPhenologyEstimator` to predict the crop growth stage at each 10-day composite time step, enforcing the monotonic order constraint via the linear-chain CRF.

## DoD artifacts
```
trained_models/phenology/
├── model.pt
├── model_card.md
└── mlflow_run_id
```

Validation checklist:
- [ ] Stage-level accuracy (spatial CV) > 0.70
- [ ] **Zero backward transitions in any Viterbi decode** — verify programmatically
- [ ] MLflow run logged
- [ ] `pytest tests/test_phenology.py -v` all green

## Architecture recap
See `fasal_netra/models/phenology.py` — already implemented.

Key classes:
- `CRFPhenologyEstimator` — GRU emission + CRF decode (already done)
- `EmissionNetwork` — bidirectional GRU (already done)
- `_build_monotonic_transition_mask` — enforces valid transitions (already done)

**Do NOT modify the architecture.** The monotonic CRF is the core technical claim.

## Training pipeline

### 4.1 Label derivation from phenology calendar
```python
# For each field, derive stage labels at each ARC time step
from fasal_netra.pipeline.label_utils import derive_stage_labels

def derive_stage_labels(
    field_row,           # GeoDataFrame row with sowing_date, crop_class
    arc_times,           # np.array of datetime64 time steps
    calendar_df,         # phenology_calendar.csv
) -> np.ndarray:         # (T,) int stage indices
    sowing = pd.to_datetime(field_row.sowing_date)
    dap_array = [(t - sowing).days for t in pd.to_datetime(arc_times)]
    crop_cal = calendar_df[calendar_df.crop_class == field_row.crop_class]
    stages = []
    for dap in dap_array:
        if dap < 0:
            stages.append(0)  # pre-sowing → treat as germination
            continue
        for _, row in crop_cal.iterrows():
            if row.dap_start <= dap <= row.dap_end:
                stages.append(PHENOLOGY_STAGES.index(row.stage))
                break
        else:
            stages.append(NUM_STAGES - 1)  # beyond harvest
    return np.array(stages, dtype=np.int64)
```

### 4.2 Phenology dataset (`fasal_netra/pipeline/phenology_dataset.py`)
```python
class PhenologyDataset(torch.utils.data.Dataset):
    """
    Each item: one field, one season.
    Returns:
      embeddings : (T, AEF_EMBED_DIM)   — AEF encoder output (pre-computed or live)
      stage_labels : (T,) int            — derived from calendar
      mask        : (T,) bool            — True = valid time step
      field_id    : int
    """
```

**Pre-compute AEF embeddings** at dataset init time to avoid re-running the encoder on every epoch. Cache to `data/arc/aef_embeddings.zarr`.

### 4.3 Training loop (`fasal_netra/pipeline/train_phenology.py`)
```python
class PhenologyTrainer(pl.LightningModule):
    def training_step(self, batch, _):
        out = self.model(
            batch["embeddings"],
            labels=batch["stage_labels"],
            mask=batch["mask"],
        )
        self.log("train_loss", out["loss"])
        return out["loss"]
```

Loss = negative CRF log-likelihood / batch_size (already in `CRFPhenologyEstimator.forward`).

### 4.4 Monotonicity verification test
```python
def test_no_backward_transitions():
    model.eval()
    for batch in test_loader:
        out = model.predict_stages(batch["embeddings"], batch["mask"])
        stages = out["stages"]  # (B, T)
        diffs = stages[:, 1:] - stages[:, :-1]   # (B, T-1)
        assert (diffs >= 0).all(), "Backward transition detected!"
```

This test must pass on every field in the test split. A single backward transition is a test failure.

### 4.5 Model card
```markdown
# Phenology Estimator — Model Card
## Model
CRFPhenologyEstimator: BiGRU emission + linear-chain CRF with monotonic transition mask
## Key claim
Zero backward transitions (maturation→vegetative etc.) achieved via masked CRF.
Verified on N=<X> test fields across 5 spatial CV folds.
## Accuracy (5-fold spatial CV, 500m buffer)
Stage accuracy mean: X.XX ± X.XX
## Stage confusion matrix
[insert confusion matrix heatmap]
## Example: senescence vs drought
Field ID <X>, cotton, Oct 2024:
- LSWI z-score: -1.8
- Naive model: STRESS ALERT
- With phenology conditioning: Stage = MATURATION, threshold = -2.5 → NO ALERT (correct)
```

The senescence vs drought example is **mandatory in the model card** — it's the single most important result to show judges.

## Paste-ready agent prompt

> You are A3, the ML agent for FASAL-NETRA. This session: Phase 4 — Phenology Estimator.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase4_phenology.md` before writing code.
> Gate-in: `data/arc/nizamabad_kharif2024.zarr` and `data/labels/phenology_calendar.csv`.
>
> Tasks:
> 1. Implement `fasal_netra/pipeline/label_utils.py` with `derive_stage_labels()`.
> 2. Implement `fasal_netra/pipeline/phenology_dataset.py` (PhenologyDataset).
> 3. Pre-compute AEF embeddings → `data/arc/aef_embeddings.zarr`.
> 4. Implement `fasal_netra/pipeline/train_phenology.py`.
> 5. Run 5-fold spatial CV. Target stage accuracy > 0.70.
> 6. Run `test_no_backward_transitions()` — must pass 100%.
> 7. Save to `trained_models/phenology/model.pt` + `model_card.md` with the senescence vs drought example.
>
> Do NOT modify `fasal_netra/models/phenology.py`.
> Write `echo "Phase 4 DoD met: $(date -u)" >> docs/status.md` when complete.
