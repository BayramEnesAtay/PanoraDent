# Common COCO segmentation evaluation

Both trained models were evaluated using COCOeval on the same 95 DENTEX test panoramas, with the longest image side at 960 pixels, a score floor of 0.001, a mask threshold of 0.5 and at most 100 detections per image. The original JSON and CSV exports are provided in this directory.

| Model | Mask AP50–95 | Mask AP50 | Mask AP75 | Box AP50–95 |
| --- | ---: | ---: | ---: | ---: |
| Mask R-CNN ResNet-50-FPN v2 | **49.11%** | 93.12% | **44.71%** | 48.71% |
| YOLO26m-seg | 48.62% | **93.17%** | 44.13% | **54.09%** |

The mask AP50–95 gap was 0.49 percentage points. This comparison uses the same scoring implementation for both models. The original Ultralytics YOLO26m-seg test mask AP50–95 was 52.25%; the shared evaluation uses the specified COCO protocol and resized input pipeline.

- [Original common score table](segmentation_coco_comparison.csv)
- [Protocol and full metrics](segmentation_coco_metrics.json)
- [Evaluation notebook](../../notebooks/06_compare_segmentation_coco.ipynb)
