# Olive detection workflow

This directory contains a standard Ultralytics RT-DETR training notebook and image/video inference utilities, alongside experimental custom model components.

See the [repository overview](../README.md) for installation, dataset requirements, training, inference commands, and current limitations.

## Entry points

- `train.ipynb`: trains the standard `rtdetr-l.pt` baseline through Ultralytics. Run Jupyter from this directory.
- `config/config.yaml`: dataset, training, and inference settings.
- `data/dataset.py`: dataset preparation and augmentation helpers.
- `inference/infer.py`: checkpoint-based image inference and video tracking/counting.
- `models/architecture.py`: experimental custom components. Its custom forward path is unfinished and is not used by the baseline notebook.
- `models/losses.py`: experimental matching and loss implementations.

Place images in `data/raw/images/` and normalized YOLO bounding-box labels in `data/raw/labels/`. Class ID 0 represents an olive. Segmentation masks from the separate legacy workflow are not bounding-box labels.

Training requires suitable annotated data and compute. No verified accuracy, counting-error, or throughput benchmark is provided. Custom CBAM/BiFPN/IoU-aware components must be integrated and evaluated before claiming improvements over the baseline.

Model weights are excluded from Git. Inference needs a compatible olive-trained checkpoint; generic pretrained weights do not establish olive detection performance.
