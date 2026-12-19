# Mask R-CNN tooth segmentation

Mask R-CNN ResNet-50-FPN v2 was fine-tuned on the same 444/95/95 DENTEX panoramas as YOLO26m-seg. It predicts an instance mask and one of the 32 permanent-tooth FDI labels.

The best checkpoint was selected at epoch 9 by validation mask AP50–95 (51.57%). Training stopped at epoch 29. The COCO test results were 49.11% mask AP50–95, 93.12% mask AP50, and 48.71% box AP50–95.

The original metric exports and epoch history are included here. See the [common COCO evaluation](../segmentation_comparison/README.md) for the controlled comparison.
