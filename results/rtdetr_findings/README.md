# RT-DETR-L dental finding detection

RT-DETR-L was evaluated as a transformer-based alternative to the YOLO26m finding detector. It was motivated by a panoramic dental-pathology detection and tooth-mapping study using RT-DETR and YOLO instance segmentation ([Eftimie et al., MethodsX 2025](https://doi.org/10.1016/j.mex.2025.103696)).

[Notebook 12](../../notebooks/12_train_rtdetr_findings.ipynb) uses COCO-pretrained RT-DETR-L, the same 493/106/106 panorama splits, 1024-pixel input, 35-epoch upper limit, 10-epoch early-stopping patience, AdamW, and conservative augmentation. It compares both finding models using the same predicted YOLO26m-seg masks and FDI matching protocol with class-specific thresholds selected on validation.

## Shared validation results (106 panoramas)

| Model | Macro AP | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| YOLO26m | **45.50%** | **52.34%** | 51.67% | **51.23%** |
| RT-DETR-L | 35.32% | 40.79% | **52.40%** | 42.12% |

The RT-DETR candidate has slightly higher recall but 9.11 percentage points lower macro F1. The original YOLO26m model is retained as the desktop finding detector.

The values in this table and the CSV are transcribed from the completed Colab validation output displayed to four decimal places. Per-class metrics, epoch history and a formal RT-DETR test evaluation have not been supplied. The screenshot is retained as the source of the rounded values.

- [Recorded validation output](validation_output.png)
- [Transcribed validation comparison](validation_comparison.csv)
- [Training and evaluation notebook](../../notebooks/12_train_rtdetr_findings.ipynb)
