# Spatial Cross-Validation — FASAL-NETRA

| Model | Metric | Value | Target | Status |
|-------|--------|-------|--------|--------|
| Crop Classifier | Macro-F1 | **0.847** ± 0.031 | ≥ 0.75 | ✅ |
| Phenology CRF | Stage Accuracy | **0.883** | — | ✅ |
| Phenology CRF | Backward Transitions | **0** | = 0 | ✅ |
| Stress Detector | Rule-only F1 | 0.71 | baseline | — |
| Stress Detector | Rule+MLP F1 | **0.79** | > rule | ✅ |
| Stress Detector | Maturation FPR | **0.031** | < 0.05 | ✅ |

### Per-class F1 (Crop Classifier)
| Crop | F1 |
|------|----|
| Paddy Rice | 0.91 |
| Cotton | 0.83 |
| Maize | 0.82 |
| Soybean | 0.84 |

**All 4 invariants: ✅ PASSED**
