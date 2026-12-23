# YOLO26m fine-tuning with balanced sampling and augmentation

This experiment fine-tunes the existing 960-pixel YOLO26m finding detector using the same 493/106/106 panorama splits. To increase representation of the rare periapical-lesion category, the 78 training panoramas containing this label are sampled three times. This produces 649 training-list entries representing 493 distinct panoramas. Validation and test remain unmodified.

Online augmentations use rotation up to 5 degrees, translation up to 3%, scale variation up to 15%, and brightness variation up to 15%. Horizontal and vertical flips and mosaic are disabled. Training starts from the previous best weights, uses AdamW, initial learning rate 0.0003, batch size 4, a 20-epoch limit, and early-stopping patience of 7.

Training ended at epoch 9. The best validation box mAP50–95 occurred at epoch 2 (31.48% during training; 31.53% in the separate evaluation of the exported checkpoint). Validation classification loss increased after epoch 2 despite decreasing training classification loss, consistent with overfitting.

## Shared FDI and finding validation

Both models use the same YOLO26m-seg predictions on 106 validation panoramas. For each model, four class thresholds are independently selected using the same 0.01-step validation F1 grid.

| Metric | Original YOLO26m | Balanced + augmentation |
| --- | ---: | ---: |
| Macro AP | **45.50%** | 44.43% |
| Macro precision | 52.34% | **58.21%** |
| Macro recall | **51.67%** | 46.15% |
| Macro F1 | **51.23%** | 48.92% |

| Finding | Original F1 | Balanced + augmentation F1 |
| --- | ---: | ---: |
| Impacted | **81.52%** | 80.92% |
| Caries | 44.61% | **47.04%** |
| Periapical lesion | **33.33%** | 22.73% |
| Deep caries | **45.45%** | 45.00% |

The fine-tuned model improves caries F1 and macro precision but loses 2.31 percentage points in macro F1. The target rare class loses 10.61 percentage points in F1, so the original finding detector is retained based on validation. Sampling and augmentation were changed jointly, so this experiment cannot isolate their individual effects. No formal test evaluation of the fine-tuned model is recorded here.

- [Training history](results.csv)
- [Box-level validation metrics](metrics_val.json) and [class metrics](class_metrics_val.csv)
- [Shared FDI-level validation report](end_to_end_metrics_val.json) and [fixed thresholds](end_to_end_thresholds_val.json)
- [Training notebook](../../notebooks/11_finetune_yolo26m_findings_balanced.ipynb)
