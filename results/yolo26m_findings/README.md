# YOLO26m full-panorama finding detector

The model detects four abnormal-tooth categories on panoramic radiographs. The dataset has 493 training, 106 validation and 106 test images. The best validation box mAP50–95 occurred at epoch 24; early stopping ended training at epoch 44.

| Metric | Validation | Test |
| --- | ---: | ---: |
| Box mAP50–95 | 32.27% | 32.02% |
| Box mAP50 | 53.04% | 48.86% |
| Precision | 48.88% | 43.51% |
| Recall | 58.41% | 53.48% |

Class-level results are available in the CSV exports. A finding refers to the annotated abnormal tooth region.

See the [end-to-end FDI and finding comparison](../end_to_end_findings/) for the selected pipeline and tooth-level scores.
