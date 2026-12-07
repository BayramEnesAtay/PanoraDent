# DENTEX tooth detection and FDI numbering

This branch contains the code and recorded results for a 32-class tooth detector trained on DENTEX panoramic dental X-rays. The detector predicts a bounding box and an FDI number for each tooth. Scripts for a separate finding detector are also included, but no trained finding-detector weights or validated finding-detector results are included here.

For the project overview and Google Drive link to the model weights, see the **README on the `main` branch**. The data preparation notebook links to the official DENTEX dataset source. Large datasets, checkpoints, and weights are intentionally excluded from Git.

## Repository layout

```text
notebooks/
  01_prepare_data.ipynb       Colab: prepare the YOLO tooth dataset
  02_train_teeth.ipynb        Colab: train, resume, evaluate, and preview
  03_compare_yolo_detectors.ipynb  Colab: compare medium detectors
  dataset_exploration.py      Inspect source annotation files
src/
  convert_dentex.py          Local DENTEX conversion pipeline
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

The local converter creates `tooth_yolo/`, `finding_yolo/`, and `diagnosis_crops/` under `data/processed/`. These scripts provide an additional local workflow. The results above come from the Colab notebooks and their prepared `teeth_v1.zip` package.

## Desktop demonstration status

The desktop application is maintained on the `feature/desktop-interface` branch. It requires both tooth-detector and finding-detector weights; a trained finding detector is not included in this branch.

This is a research prototype for visualizing model predictions, not a clinical diagnostic tool.
