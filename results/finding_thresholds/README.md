# Finding threshold refinement

The original YOLO26m finding detector and YOLO26m-seg weights were held fixed. The same 106 validation and 106 test panoramas were evaluated with 960-pixel input, multi-label class-aware NMS, a minimum finding confidence of 0.001, tooth confidence 0.25, and mask-box association IoU of at least 0.20.

Three decision rules were compared using the same per-FDI, per-finding scores. Thresholds are ordered as impacted, caries, periapical lesion, and deep caries.

| Decision rule | Thresholds | Validation macro F1 | Test macro F1 | Test macro precision | Test macro recall |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous F1 grid | 0.35 / 0.20 / 0.15 / 0.25 | 50.79% | 44.51% | 46.30% | 43.49% |
| Refined F1 grid (0.01 step) | 0.39 / 0.14 / 0.15 / 0.26 | **51.24%** | **45.13%** | 46.11% | 46.01% |
| F2 grid (0.01 step) | 0.06 / 0.06 / 0.04 / 0.07 | 47.13% | 44.75% | 37.74% | **58.62%** |

| Decision rule | Test true positive | Test false positive | Test false negative |
| --- | ---: | ---: | ---: |
| Previous F1 grid | 245 | 280 | 283 |
| Refined F1 grid | 278 | 380 | 250 |
| F2 grid | 359 | 729 | 169 |

The refined F1 thresholds produce 33 additional true-positive pairs at the cost of 100 additional false-positive pairs on test. To limit false-positive findings in the desktop prototype, the original validation-selected thresholds are retained. Macro F1 remains the experiment comparison metric. The F2 thresholds substantially increase recall and false positives. All new thresholds were chosen only on validation. The repeated evaluation uses the existing internal test split; this is not an independent external validation.

- [Validation report](validation.json)
- [Test report](test.json)

To reproduce, collect the original detector's per-FDI scores using [notebook 09](../../notebooks/09_compare_end_to_end_findings.ipynb) with the same weights and dataset. Evaluate thresholds from 0.01 to 0.95 in steps of 0.01 per finding on validation, selecting the highest F1 or F2 (higher threshold on ties). Apply the frozen thresholds to the test scores. The reports preserve the per-class metrics and confusion counts.
