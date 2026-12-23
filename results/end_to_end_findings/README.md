# End-to-end FDI and dental finding comparison

Both pipelines use the same trained YOLO26m-seg model to identify tooth masks and FDI codes. The evaluation uses the original 106 validation and 106 test panoramas from the DENTEX finding dataset, with 32 FDI slots and four independent finding labels per panorama. A correct positive requires the FDI code and finding class to match the annotation. Unannotated label pairs are treated as negative under this evaluation protocol.

- **YOLO26m-seg + ResNet50:** crop each predicted tooth mask's bounding rectangle with 25% padding per side; predict four finding scores from the crop.
- **YOLO26m-seg + YOLO26m:** detect findings on the full panorama; assign each finding box to the predicted tooth mask with highest mask-box IoU, requiring IoU of at least 0.20.

The highest-confidence mask is retained for each repeated FDI. ResNet50's existing validation-selected thresholds are 0.40, 0.50, 0.90, and 0.30 (impacted, caries, periapical lesion, deep caries). The YOLO finding thresholds were selected on the panorama validation set by classwise F1 (0.35, 0.20, 0.15, 0.25). Both threshold sets are fixed on test. Macro F1 is the primary decision metric; macro AP measures the ranking of the four tooth-level finding scores.

## Results

| Pipeline | Validation macro F1 | Test macro F1 | Test macro AP | Test macro precision | Test macro recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO26m-seg + ResNet50 | 44.70% | 43.40% | 39.94% | 43.66% | **46.99%** |
| YOLO26m-seg + YOLO26m | **50.79%** | **44.51%** | **42.50%** | **46.30%** | 43.49% |

| Finding | Test support | ResNet50 F1 | YOLO26m F1 |
| --- | ---: | ---: | ---: |
| Impacted | 91 | 83.08% | **89.73%** |
| Caries | 328 | 37.25% | **39.30%** |
| Periapical lesion | 24 | **22.73%** | 14.29% |
| Deep caries | 85 | 30.53% | **34.72%** |

YOLO26m is selected for the desktop prototype based on the higher validation macro F1 and the supporting test results (1.11 percentage points higher macro F1). ResNet50 retains a recall advantage overall and a periapical-lesion F1 advantage. The small test gap does not establish a statistically significant difference.

## Limitations

- Predicted FDI codes cover 495 of 519 annotated abnormal-tooth slots (95.38%). FDI slot coverage alone does not verify localization or mask quality; 142 duplicate FDI predictions were recorded.
- 355 finding boxes could not be assigned at the detector score floor of 0.001. This includes low-confidence boxes below the final decision thresholds.
- The earlier crop-only ResNet50 F1 of 61.69% was measured on prepared crops with a different evaluation scope. The present results include predicted tooth localization and numbering; the values should be interpreted separately.
- Periapical lesion has only 24 positive test labels and both pipelines perform poorly on that category. Unannotated labels and the absence of an external test cohort limit interpretation. The application is a research demonstration.

## Reproduction

Run [notebook 09](../../notebooks/09_compare_end_to_end_findings.ipynb) in Colab with a GPU and the previously exported Drive weights and dataset packages. No new training is required. Files below are the original exported results.

- [Validation and test comparison](end_to_end_comparison.csv)
- [Full test report and protocol](metrics_test.json)
- [Class-level test results](class_metrics_test.csv)
