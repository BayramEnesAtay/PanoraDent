# DENTEX tooth detection, segmentation and dental findings

This branch contains the recorded PanoraDent DENTEX experiments for tooth detection, FDI numbering, instance segmentation and dental findings. The findings experiments compare a full-panorama YOLO26m detector with a ResNet50 classifier trained on individual tooth crops.

For the project overview and Google Drive link to the model weights, see the **README on the `main` branch**. The data preparation notebook links to the official DENTEX dataset source. Large datasets, checkpoints, and weights are intentionally excluded from Git.

## Repository layout

```text
notebooks/
  01_prepare_data.ipynb       Colab: prepare the YOLO tooth dataset
  02_train_teeth.ipynb        Colab: train, resume, evaluate, and preview
  03_compare_yolo_detectors.ipynb  Colab: compare medium detectors
  04_train_yolo26m_seg.ipynb   Colab: train YOLO instance masks
  05_train_mask_rcnn.ipynb     Colab: train Mask R-CNN
  06_compare_segmentation_coco.ipynb  Colab: common segmentation evaluation
  07_train_tooth_findings.ipynb  Colab: panorama finding detection
  08_train_resnet50_findings.ipynb  Colab: multi-label tooth classification
  09_compare_end_to_end_findings.ipynb  Colab: shared FDI and finding evaluation
  11_finetune_yolo26m_findings_balanced.ipynb  Colab: balanced fine-tuning and shared validation
  12_train_rtdetr_findings.ipynb  Colab: RT-DETR-L and shared validation
  dataset_exploration.py      Inspect source annotation files
src/
  convert_dentex.py          Local DENTEX conversion pipeline
  prepare_dentex_segmentation.py  Convert original tooth polygons
  prepare_dentex_findings.py  Prepare abnormal-tooth detection data
  prepare_dentex_tooth_crops.py  Prepare multi-label tooth crops
  train_tooth_detector.py    Local tooth-detector training script
  train_finding_detector.py  Finding-detector training script
  train_diagnosis_classifier.py  Alternative crop-classifier script
results/tooth_detector/       Metrics, training curves, settings, and prediction examples
docs/                         Technical report
data/README.md                Local data layout
requirements.txt              Local Python dependencies
```

`data/raw/`, `data/processed/`, `models/`, and `runs/` are local working directories. They and their large contents are not part of the Git repository.

## Medium model comparison in Colab

Open [the comparison notebook](notebooks/03_compare_yolo_detectors.ipynb) and run its first code cell to check the existing Drive package. The notebook expects the PanoraDent shortcut in My Drive and reads PanoraDent/datasets/teeth_v1.zip from there.

Start with the default smoke run on a Colab GPU, then switch to full for the 50-epoch YOLOv8m run. Use the same package, splits, resolution, batch and seed for YOLO11m and YOLO26m. The notebook saves checkpoints and results by model and run settings under PanoraDent-deneyler in My Drive. Select each model's checkpoint on validation, then evaluate all four checkpoints on the same test split. See the [comparison results](results/yolo_detection/README.md) and the [architecture plan](MIMARI_PLAN.md).

## YOLO26m-seg instance segmentation

The segmentation experiment predicts one mask and one FDI class per tooth. The [Colab notebook](notebooks/04_train_yolo26m_seg.ipynb) reads the prepared ZIP from My Drive under PanoraDent-deneyler/datasets. Start with the smoke run before launching full training on a GPU. Results and checkpoints are written to PanoraDent-deneyler/segmentasyon. The notebook also exports previews showing the masks and FDI labels.

### Prepare the segmentation ZIP

Use Python 3.11 or newer, the existing tooth detection package and the original DENTEX quadrant-enumeration JSON. The annotation file is training_data/quadrant_enumeration/train_quadrant_enumeration.json inside the official training archive. [DENTEX data archive](https://zenodo.org/records/7812323)

~~~bash
python src/prepare_dentex_segmentation.py data/processed/teeth_v1.zip data/raw/train_quadrant_enumeration.json data/processed/teeth_seg_v1.zip
~~~

The converter preserves the 444/95/95 image split and the 32-class mapping. Each new label row contains the FDI class index and width- and height-normalized polygon coordinates. The ZIP contains the original images, split lists, polygon labels and data.yaml. Upload the prepared ZIP to Drive for the Colab run.

See the [recorded YOLO26m-seg results](results/yolo26m_seg/README.md) for the validation metrics and epoch history.

## Mask R-CNN and common segmentation evaluation

The [Mask R-CNN notebook](notebooks/05_train_mask_rcnn.ipynb) uses the same tooth segmentation package and 444/95/95 image split as YOLO26m-seg. The [common COCO evaluation notebook](notebooks/06_compare_segmentation_coco.ipynb) evaluates both stored weights under the same protocol. See the [Mask R-CNN results](results/maskrcnn_r50_fpn_v2/) and [common test results](results/segmentation_comparison/).

## Dental finding experiments

The [YOLO26m notebook](notebooks/07_train_tooth_findings.ipynb) detects the four DENTEX abnormal-tooth categories. The [ResNet50 notebook](notebooks/08_train_resnet50_findings.ipynb) learns four independent labels from individual tooth crops with weighted binary cross-entropy. Both use panorama-level split assignments derived from the existing tooth dataset.

### Prepare the finding packages

Use Python 3.11+ and Pillow. Download the [official DENTEX training archive](https://zenodo.org/records/7812323) and extract its quadrant-enumeration annotation JSON. The existing teeth_seg_v1.zip is produced by the segmentation converter described above.

~~~bash
python src/prepare_dentex_findings.py data/raw/training_data.zip data/processed/teeth_seg_v1.zip data/processed/findings_v1.zip
python src/prepare_dentex_tooth_crops.py data/processed/findings_v1.zip data/processed/teeth_seg_v1.zip data/raw/train_quadrant_enumeration.json data/processed/tooth_findings_cls_v1.zip
~~~

The detection dataset retains the split assignments of 260 exact-image matches with the tooth dataset. Remaining images are grouped by RGB pixel hash and stratified across the four labels. The crop dataset uses the same panorama splits and 25% padding on each side. Original annotations and model weights remain in Drive. Upload the ZIP packages to PanoraDent-deneyler/datasets in My Drive.

- [YOLO26m finding results](results/yolo26m_findings/)
- [ResNet50 crop classification results](results/resnet50_findings/)

## End-to-end finding comparison

[Notebook 09](notebooks/09_compare_end_to_end_findings.ipynb) compares the two finding pipelines on the same 106 validation and 106 test panoramas using predicted YOLO26m-seg tooth masks and FDI codes. YOLO26m finding detection with FDI matching achieved 50.79% validation macro F1 and 44.51% test macro F1; the ResNet50 pipeline achieved 44.70% and 43.40%, respectively. The YOLO finding pipeline is selected for the planned desktop integration.

- [End-to-end protocol and results](results/end_to_end_findings/)
- [Visual project flow (three-page PDF, Turkish)](docs/PROJE_AKISI.pdf)
- [Written project summary (Turkish)](docs/PROJE_OZETI.md)

## Balanced fine-tuning experiment

[Notebook 11](notebooks/11_finetune_yolo26m_findings_balanced.ipynb) fine-tunes the original finding weights with rare-class oversampling and conservative augmentation. On the same 106 validation panoramas, macro F1 decreased from 51.23% to 48.92% despite higher precision and caries F1. The previous model was retained. See the [experiment report and original outputs](results/yolo26m_balanced_aug/).

## Finding decision thresholds

The original finding detector was evaluated with refined validation F1 thresholds (0.39, 0.14, 0.15, 0.26). Test macro F1 moved from 44.51% to 45.13%, but the 33 additional true positives came with 100 additional false positives. The previous thresholds were retained for desktop use. See the [threshold comparison](results/finding_thresholds/).

## Transformer-based alternative

[Notebook 12](notebooks/12_train_rtdetr_findings.ipynb) evaluates RT-DETR-L at 1024 pixels. It obtained 42.12% validation macro F1 on the same 106 panoramas versus 51.23% for the existing YOLO26m finding detector. The original YOLO pipeline and thresholds were retained. See the [rounded validation results](results/rtdetr_findings/).

## Reproduce the recorded tooth-detector experiment

1. Open [`01_prepare_data.ipynb`](notebooks/01_prepare_data.ipynb) in Google Colab. It uses an existing `/MyDrive/DENTEX/datasets/teeth_v1.zip` when available. Otherwise it builds that package from `dentex_teeth_subset.zip` uploaded to Colab or stored in Drive under `raw/`; if neither exists, it downloads the official training archive. Update `drive_root` in the first configuration cell if your Drive layout differs.
2. Inspect the prepared dataset and FDI labels using the final cells of that notebook.
3. Open [`02_train_teeth.ipynb`](notebooks/02_train_teeth.ipynb). Its default `mode = 'smoke'` runs a short check. Set `mode = 'full'` to run the recorded 50-epoch configuration. Full training requires a GPU. The notebook pins Ultralytics to `8.3.200` and saves checkpoints and the exported model to Drive.
4. Evaluate on the test split with the last cell of the training notebook. Use the same `teeth_v1.zip` package and split manifest when comparing results; rerunning the separate local conversion pipeline may produce a different split.

The committed notebook versions contain source code without large embedded cell outputs. The measured outputs are stored separately in [`results/tooth_detector/`](results/tooth_detector/).

## Recorded results

The saved test evaluation covers **95 images**:

| Metric | Value |
| --- | ---: |
| Precision | 0.9180 |
| Recall | 0.9235 |
| mAP@0.50 | 0.9450 |
| mAP@0.50:0.95 | 0.5217 |

See [`metrics.json`](results/tooth_detector/metrics.json) for exact values, [`results.csv`](results/tooth_detector/results.csv) for the training history, and [`args.yaml`](results/tooth_detector/args.yaml) for the recorded training settings. The same directory contains plots and five prediction examples. These are **tooth-detection** results; they do not measure dental findings or clinical accuracy.

## Run the local scripts

From the repository root, create a Python environment and install the local dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Extract `training_data.zip` under `data/raw/`, keeping its internal directory structure. Then run:

```powershell
python notebooks/dataset_exploration.py --data-dir data/raw
python src/convert_dentex.py --input-dir data/raw --output-dir data/processed
python src/train_tooth_detector.py --data data/processed/tooth_yolo/data.yaml --epochs 30
```

The local converter creates `tooth_yolo/`, `finding_yolo/`, and `diagnosis_crops/` under `data/processed/`. These scripts provide an additional local workflow. The recorded YOLOv8n baseline uses teeth_v1.zip. The additional experiments use the packages documented in their sections.

## Desktop demonstration status

The desktop application is maintained on the feature/desktop-interface branch. Its current inference pipeline uses the original tooth detector. The selected YOLO26m-seg and YOLO26m finding pipeline is ready for planned desktop integration.

This is a research prototype for visualizing model predictions, not a clinical diagnostic tool.
