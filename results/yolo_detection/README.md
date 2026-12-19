# DENTEX tooth detection comparison

The experiment compares four 32-class FDI tooth detectors. YOLOv8n and YOLOv8m provide a within-family comparison. YOLOv8m, YOLO11m and YOLO26m compare the medium variants across three families. The medium runs shared the DENTEX split, 960-pixel input, batch size 4, seed 42 and a 50-epoch cap with patience 20.

For each model, the training run selected its checkpoint using validation box mAP50–95. We then evaluated the four selected weights on the same 95 held-out DENTEX images at 960 pixels with batch size 4. Validation scores are listed in the [architecture plan](../../MIMARI_PLAN.md).

| Model | Test box mAP50–95 | Test box mAP50 | Test precision | Test recall |
| --- | ---: | ---: | ---: | ---: |
| YOLOv8n | 51.64% | 94.43% | 91.81% | 92.32% |
| YOLOv8m | 53.90% | 94.89% | 92.43% | 93.15% |
| YOLO11m | 53.45% | 95.37% | 92.21% | 93.58% |
| YOLO26m | **54.10%** | **96.03%** | **92.79%** | **94.46%** |

YOLO11m led on validation box mAP50–95. YOLO26m led on the shared test set, 2.46 percentage points ahead of YOLOv8n and 0.20 points ahead of YOLOv8m on box mAP50–95. The gap between the three medium models was below 0.65 percentage points on this test split.

The table rounds the values from the [original Colab test export](model_test_comparison.csv) to two decimal places. The dataset and trained weights are stored in Drive.

## Training records

- [yolov8m epoch history and validation metrics](yolov8m/)
- [yolo11m epoch history and validation metrics](yolo11m/)
- [yolo26m epoch history and validation metrics](yolo26m/)
