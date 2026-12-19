# YOLO26m-seg validation results

The model learned 32 FDI classes and an instance mask for each annotated tooth. The DENTEX segmentation package preserves the same 444 training, 95 validation and 95 test images as the detection experiment.

The selected checkpoint peaked at 56.41% validation mask mAP50–95 in epoch 16. Training stopped at epoch 36 with patience 20. The values below come from a separate evaluation of the exported weight on the 95 validation images.

| Output | mAP50–95 | mAP50 | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Mask | 56.20% | 94.22% | 91.83% | 91.19% |
| Box | 58.08% | 94.45% | 91.85% | 91.20% |

The detection experiments used the supplied DENTEX boxes. The segmentation evaluation derives its reference boxes from the polygons. The mask scores in this report are validation scores.

- [Original validation export](metrics_val.json)
- [Original epoch history](results.csv)
- [Training and mask-only previews](../../notebooks/04_train_yolo26m_seg.ipynb)

The separate Ultralytics test report is recorded in [metrics_test.json](metrics_test.json), transcribed from the JSON reported after the Colab test. The [common COCO evaluation](../segmentation_comparison/README.md) provides the shared-protocol comparison with Mask R-CNN.
