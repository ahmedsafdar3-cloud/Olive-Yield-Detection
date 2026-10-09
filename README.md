# OliveVision: Olive Detection and Counting

Computer vision experiments for identifying and counting olives in images and video. The repository contains an RT-DETR object-detection workflow and a separate segmentation-based counting pipeline. Olive counts can support yield assessment; converting counts into harvest weight or orchard-wide yield requires additional measurements and calibration.

## Workflows

| Workflow | Location | Approach |
| --- | --- | --- |
| Object detection | `olive_detection/` | Ultralytics RT-DETR training, evaluation, export, and image/video inference |
| Segmentation and counting | `olive_dataset/Main/` | FCN segmentation, CNN blob counting, and linear-regression count correction |

The detection workflow uses standard Ultralytics RT-DETR in its training notebook. `models/architecture.py` also contains experimental CBAM, BiFPN, attention, and IoU-head components, but these are not integrated into the notebook's training path. The custom model's forward method is incomplete. These components should not be interpreted as a validated enhanced RT-DETR implementation.

## Features

- Detection notebook with dataset preparation, exploratory analysis, training, validation, and export steps.
- Configurable data split, input resolution, training settings, and inference thresholds.
- Image, webcam, and video inference with olive counts and visual annotations.
- Lightweight tracking and region-of-interest filtering in the inference code.
- An alternative image-mask segmentation workflow with local and Colab notebooks.

## Technology

Python, PyTorch, Torchvision, Ultralytics, OpenCV, Albumentations, NumPy, SciPy, Matplotlib, YAML, and Jupyter.

## Repository structure

```text
Olive-Yield-Detection/
├── README.md
├── .gitignore
├── olive_detection/
│   ├── train.ipynb              # RT-DETR training and evaluation
│   ├── requirements.txt         # Detection workflow dependencies
│   ├── config/config.yaml       # Dataset, training, and inference settings
│   ├── data/dataset.py          # Data preparation and loading
│   ├── data/raw/                # Detection images and box labels
│   ├── data/processed/          # Train/validation/test data
│   ├── models/                  # Experimental architecture and losses
│   ├── inference/infer.py       # Image, webcam, and video inference
│   └── utils/                  # Metrics and visualization helpers
└── olive_dataset/
    ├── patchify/                # Image patches for segmentation
    ├── patchify_mask/           # Corresponding segmentation masks
    └── Main/
        ├── models.py           # FCN, CNN counter, regression correction
        ├── dataset.py          # Image-mask data loading
        ├── pipeline.py         # Segmentation/counting orchestration
        ├── train.ipynb         # Local segmentation workflow
        └── train_colab.ipynb    # Colab segmentation workflow
```

## Setup

Use Python 3.11+ with compatible PyTorch and Torchvision versions. CUDA-capable hardware is useful for training; choose a PyTorch installation appropriate for your hardware.

```bash
git clone https://github.com/ahmedsafdar3-cloud/Olive-Yield-Detection.git
cd Olive-Yield-Detection
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the detection workflow dependencies:

```bash
python -m pip install -r olive_detection/requirements.txt
```

## Data preparation

### Detection data

From inside `olive_detection/`, the default configuration expects:

```text
data/raw/
├── images/
│   ├── image_001.jpg
│   └── image_002.jpg
└── labels/
    ├── image_001.txt
    └── image_002.txt
```

Each label line uses YOLO box format:

```text
0 x_center y_center width height
```

Coordinates are normalized to the range 0-1; class `0` is olive. Image and label files should have matching base names. Review `config/config.yaml` before training. The notebook prepares the train/validation/test split and generates `data/data.yaml`; regenerate it on your machine rather than relying on the absolute path stored in the existing YAML file.

### Segmentation data

The segmentation workflow uses image patches in `olive_dataset/patchify/` and matching masks in `olive_dataset/patchify_mask/`. These masks are different from detection-box labels and should not be used interchangeably. The CNN counting and regression stages require additional counting annotations described in [the segmentation workflow notes](olive_dataset/Main/README.md).

## Training and evaluation

For RT-DETR, start Jupyter from the detection directory so its relative paths resolve correctly:

```bash
cd olive_detection
jupyter notebook train.ipynb
```

Review the configuration, dataset paths, device, and training arguments, then execute the notebook in order. It loads `rtdetr-l.pt` through Ultralytics, trains on the configured dataset, evaluates a trained checkpoint, and includes export steps. Initial pretrained-weight download requires network access.

For the separate segmentation workflow, open `olive_dataset/Main/train.ipynb` or `train_colab.ipynb` and update its dataset paths before running. Some segmentation scripts retain machine-specific paths and require adjustment.

## Detection inference

Inference requires an olive-trained Ultralytics RT-DETR checkpoint. Model weights are excluded from Git by `.gitignore`; place a compatible checkpoint at `olive_detection/models/checkpoints/best.pt` or supply its path explicitly. Generic COCO-pretrained weights are not an olive-trained model.

Run these commands from `olive_detection/`:

```bash
# Single image
python inference/infer.py --weights models/checkpoints/best.pt --image data/raw/images/image_001.jpg

# Webcam
python inference/infer.py --weights models/checkpoints/best.pt --source 0

# Video with output recording
python inference/infer.py --weights models/checkpoints/best.pt --source sample.mp4 --save
```

The example image and video paths must be replaced with files that exist on your machine. OpenCV inference opens a display window. For video, `q` quits, `s` saves a screenshot, and `r` toggles the configured region of interest.

## Current status and limitations

- This repository contains experimental workflows. End-to-end training and inference were not rerun as part of this documentation update.
- No independently verified accuracy or throughput benchmark is reported here. Quantitative claims should include the checkpoint, dataset split, hardware, and evaluation procedure.
- Trained model weights and a documented model release are not currently provided with the source.
- The existing segmentation preview in `olive_dataset/Main/segmentation_results.png` includes empty predicted masks; it is not evidence of successful counting performance.
- The custom architecture needs integration and validation before comparisons with the standard RT-DETR baseline are meaningful.
- Video tracking counts active tracks; it does not by itself establish the unique total olives across an entire orchard or eliminate all double counting.

## Next steps

1. Publish a reproducible baseline with held-out detection metrics and counting error.
2. Provide a representative annotated prediction example and document the checkpoint used.
3. Replace machine-specific data paths with portable configuration.
4. Document dataset provenance, annotation methodology, and data usage terms.
5. Add a model release and a small reproducible inference example.

Author: Ahmed Safdar
