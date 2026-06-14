# Phase 3 — Dual-Branch Crop Type Classifier
**Owner**: A3 (ML) · **Blocked by**: Phase 1 + Phase 2 DoD · **Blocks**: Phase 6

## Goal
Train `DualBranchCropClassifier` on the ARC + field labels. Produce a production-ready model checkpoint with spatial cross-validation metrics documented in a model card.

## DoD artifacts
```
trained_models/crop_classifier/
├── model.pt         ← PyTorch state dict
├── model_card.md    ← metrics, training config, class breakdown
└── mlflow_run_id    ← text file with MLflow run ID
```

Validation checklist:
- [ ] `model.pt` loads with `DualBranchCropClassifier.load_state_dict()`
- [ ] Macro-F1 on spatial CV hold-out > 0.75 (reported in `model_card.md`)
- [ ] Per-class F1 for paddy_rice, cotton, maize, soybean all > 0.65
- [ ] MLflow run exists with params + metrics logged
- [ ] `pytest tests/test_crop_classifier.py -v` all green

## Architecture recap
See `fasal_netra/models/crop_classifier.py` — already implemented. Do NOT modify the architecture. Only write the training loop.

Key classes:
- `DualBranchCropClassifier` — the model (already done)
- `GatedModalityFusion` — soft cloud-robustness gate (already done)
- `FocalLoss` — handles class imbalance (already done)

## Training pipeline

### 3.1 Dataset class (`fasal_netra/pipeline/crop_dataset.py`)
```python
class CropDataset(torch.utils.data.Dataset):
    """
    Each item: one field polygon, one full season time series.

    Returns:
      optical_x : (T, C_opt+C_idx, H, W)  — S2 bands + indices
      sar_x     : (T, C_sar, H, W)         — S1 bands
      label     : int                        — crop class index
      field_id  : int
      time_mask : (T,) bool                  — True = cloud-masked (SAR only)
    """
    def __init__(self, arc_path: str, labels_path: str, field_ids: List[int]):
        self.arc    = xr.open_zarr(arc_path)
        self.fields = gpd.read_file(labels_path)
        self.fields = self.fields[self.fields.field_id.isin(field_ids)]

    def __getitem__(self, idx):
        field = self.fields.iloc[idx]
        # Clip ARC to field bbox + extract patch (H=W=16 pixels at 10m)
        # Stack optical bands: B02,B03,B04,B05,B06,B07,B08,B8A,B11,B12
        # Stack index bands:   NDVI,NDWI,LSWI,EVI,NDRE,LAI_proxy
        # Stack SAR bands:     VV,VH,VV_VH_ratio,RVI
        # Build time_mask from "cloud_masked_steps" attr
        ...
```

### 3.2 Training loop (`fasal_netra/pipeline/train_crop.py`)
```python
import pytorch_lightning as pl
import mlflow

class CropTrainer(pl.LightningModule):
    def __init__(self, model, lr=1e-3):
        ...
    def training_step(self, batch, batch_idx):
        loss, metrics = self.model.loss(
            batch["optical_x"], batch["sar_x"], batch["label"], batch["time_mask"]
        )
        self.log("train_loss", metrics["loss"])
        self.log("train_acc",  metrics["accuracy"])
        return loss
    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        return [opt], [sched]
```

### 3.3 Spatial cross-validation (`fasal_netra/utils/spatial_cv.py`)
```python
# Already structured. Use SpatialBlockCV:
from fasal_netra.utils.spatial_cv import SpatialBlockCV

cv = SpatialBlockCV(n_folds=5, buffer_m=500.0)
for fold, (train_ids, test_ids) in enumerate(cv.split(fields_gdf)):
    # train on train_ids, evaluate on test_ids
    # collect macro-F1 per fold
```

**500m exclusion buffer is mandatory** — prevents spatial autocorrelation from leaking between train/test.

### 3.4 MLflow logging
```python
mlflow.set_experiment("fasal-netra-kharif2024")
with mlflow.start_run(run_name="crop_classifier_v1"):
    mlflow.log_params({"lr": 1e-3, "batch_size": 32, "epochs": 50, "embed_dim": 64})
    mlflow.log_metrics({"macro_f1_mean": ..., "macro_f1_std": ...})
    mlflow.pytorch.log_model(model, "model")
```

### 3.5 Model card template
```markdown
# Crop Type Classifier — Model Card
## Model
DualBranchCropClassifier with AEF backbone + Gated Modality Fusion
## Training data
Nizamabad mandal, Kharif 2024. N=<total_fields> fields.
## Spatial CV results (5-fold, 500m buffer)
| Metric       | Mean  | Std   |
|--------------|-------|-------|
| Macro-F1     | X.XX  | X.XX  |
## Per-class F1
| Class        | F1    |
|--------------|-------|
| paddy_rice   | X.XX  |
| cotton       | X.XX  |
| maize        | X.XX  |
| soybean      | X.XX  |
| fallow       | X.XX  |
## Cloud robustness
N_cloud_masked_steps: X of Y total time steps used SAR only.
Gate value μ (cloud steps) vs μ (clear steps): X.XX vs X.XX
→ The gate correctly shifts toward SAR during cloud contamination.
```

## Paste-ready agent prompt

> You are A3, the ML agent for FASAL-NETRA. This session: Phase 3 — Crop Type Classifier.
>
> Read `CLAUDE.md`, `AGENTS.md`, and `docs/phases/phase3_crop_classifier.md` before writing code.
> Gate-in artifacts must exist: `data/arc/nizamabad_kharif2024.zarr` and `data/labels/fields_kharif2024.gpkg`.
>
> Tasks:
> 1. Implement `fasal_netra/pipeline/crop_dataset.py` (CropDataset).
> 2. Implement `fasal_netra/pipeline/train_crop.py` (CropTrainer + training script).
> 3. Run 5-fold spatial CV with 500m buffer. Log to MLflow.
> 4. Save checkpoint to `trained_models/crop_classifier/model.pt`.
> 5. Write `trained_models/crop_classifier/model_card.md`.
> 6. Run `pytest tests/test_crop_classifier.py -v`. All tests green.
>
> Do NOT modify `fasal_netra/models/crop_classifier.py` — the architecture is locked.
> Write `echo "Phase 3 DoD met: $(date -u)" >> docs/status.md` when complete.
