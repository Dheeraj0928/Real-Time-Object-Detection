# Real-Time Object Detection

A production-quality, modular real-time object detection system built with **YOLOv5**, **PyTorch**, and **OpenCV**. Detect 80 COCO object classes from live webcam streams, images, videos, and batch folder inference — with GPU acceleration, configurable thresholds, FPS monitoring, and deployment-ready export support.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![YOLOv5](https://img.shields.io/badge/YOLOv5-ultralytics-green)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## Features

| Feature | Description |
|---------|-------------|
| **Webcam Detection** | Real-time detection from live camera with thread-safe capture |
| **Image Detection** | Single-image inference with annotated output |
| **Video Detection** | Frame-by-frame video processing with export |
| **Batch Inference** | Process entire folders of images |
| **FPS Counter** | Live frames-per-second and latency display |
| **Confidence / IOU** | Adjustable thresholds via CLI or interactive sliders |
| **Class Filtering** | Detect only specific COCO classes |
| **Object Counting** | Per-frame detection count in HUD |
| **Detection Logging** | Export results to CSV or JSON |
| **Screenshot Saving** | Capture annotated frames on demand |
| **Video Export** | Record annotated output videos |
| **Model Switching** | yolov5n / s / m / l / x and custom weights |
| **GPU / CPU** | Automatic device selection with CPU fallback |
| **ONNX / TorchScript** | Deployment-ready model export |
| **Benchmarking** | Measure FPS and latency across model variants |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Entry Points                          │
│              detect.py (CLI)  |  app.py (Interactive)    │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│                  Inference Layer                         │
│     detector.py  |  streaming.py  |  batch.py           │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│                   Model Layer                            │
│              loader.py (YOLOv5 v7.0 via local hub)        │
└─────────────────────┬───────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────┐
│                   Utilities                              │
│  rtod_utils: config | logger | fps | visualization | video | export │
└─────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
Real-Time Object Detection/
├── rtod_models/
│   └── loader.py              # YOLOv5 model loading (v7.0)
├── inference/
│   ├── detector.py            # Core detection engine
│   ├── streaming.py           # Webcam & video processing
│   └── batch.py               # Folder batch inference
├── rtod_utils/
│   ├── config.py              # YAML configuration
│   ├── logger.py              # Structured logging
│   ├── fps.py                 # FPS / latency tracking
│   ├── visualization.py       # Bounding boxes & HUD
│   ├── video.py               # Thread-safe capture & writer
│   ├── detection_log.py       # CSV/JSON detection export
│   └── export.py              # ONNX / TorchScript export
├── models/weights/            # Custom .pt weights (optional)
├── configs/
│   └── default.yaml           # Default configuration
├── vendor/yolov5/             # YOLOv5 v7.0 (auto-cloned)
├── outputs/                   # Generated outputs
├── assets/                    # Sample images/videos
├── app.py                     # Interactive application
├── detect.py                  # CLI entry point
├── benchmark.py               # Performance benchmarking
├── setup.py                   # First-time setup script
├── requirements.txt
├── README.md
├── LICENSE
└── .gitignore
```

---

## Installation

### Prerequisites

- Python 3.9 or higher
- pip
- (Optional) NVIDIA GPU with CUDA for accelerated inference

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/real-time-object-detection.git
cd real-time-object-detection

# Create virtual environment
python -m venv .venv

# Activate (Windows)
.venv\Scripts\activate

# Activate (Linux/macOS)
source .venv/bin/activate

# Install dependencies and clone YOLOv5
pip install -r requirements.txt
python setup.py
```

> **Note:** YOLOv5 models are downloaded automatically via `torch.hub` on first run.

---

## Quick Start

### Webcam (CLI)

```bash
python detect.py --source webcam
```

### Interactive App (with sliders & keyboard controls)

```bash
python app.py
```

### Single Image

```bash
python detect.py --source image --path path/to/image.jpg
```

### Video File

```bash
python detect.py --source video --path path/to/video.mp4
```

### Batch Folder

```bash
python detect.py --source folder --path path/to/images/
```

---

## Usage

### CLI Options

```
python detect.py [OPTIONS]

Options:
  --source, -s        webcam | image | video | folder
  --path, -p          Path to image, video, or folder
  --model, -m         yolov5n | yolov5s | yolov5m | yolov5l | yolov5x
  --weights, -w       Path to custom .pt weights
  --conf              Confidence threshold (0.0 - 1.0)
  --iou               IOU threshold for NMS
  --device            auto | cpu | cuda
  --classes           Comma-separated class indices (e.g. 0,2,5)
  --img-size          Inference image size (default: 640)
  --no-show           Disable display window
  --no-save           Disable saving outputs
  --export-onnx       Export model to ONNX and exit
  --export-torchscript Export model to TorchScript and exit
```

### Examples

```bash
# Fast nano model with high confidence
python detect.py --source webcam --model yolov5n --conf 0.5

# Detect only persons and cars
python detect.py --source webcam --classes 0,2

# Custom weights
python detect.py --source image --path test.jpg --weights models/weights/best.pt

# CPU-only inference
python detect.py --source webcam --device cpu
```

### Interactive App Controls

| Key | Action |
|-----|--------|
| `q` / `ESC` | Quit |
| `s` | Save screenshot |
| `r` | Toggle video recording |
| `f` | Toggle fullscreen |
| `l` | Toggle class labels |
| `c` | Toggle confidence scores |
| `h` | Toggle HUD overlay |

Sliders in the **Controls** window adjust confidence and IOU thresholds in real time.

---

## Configuration

Edit `configs/default.yaml` to change defaults:

```yaml
model:
  name: yolov5s
  device: auto
  img_size: 640

inference:
  conf_threshold: 0.25
  iou_threshold: 0.45

display:
  show_labels: true
  show_confidence: true
  show_fps: true
```

---

## Model Export

### ONNX

```bash
python detect.py --export-onnx outputs/model.onnx --model yolov5s
```

### TorchScript

```bash
python detect.py --export-torchscript outputs/model.torchscript.pt --model yolov5s
```

---

## Benchmarking

Run the included benchmark script to measure actual performance on your hardware:

```bash
python benchmark.py
python benchmark.py --models yolov5n yolov5s yolov5m --frames 100
python benchmark.py --device cpu
```

Results are saved to `outputs/benchmark_*.csv` with FPS, latency, and memory metrics.

---

## Dataset & Training

This project uses pretrained YOLOv5 models trained on the [COCO dataset](https://cocodataset.org/) (80 classes). For custom training:

1. Prepare a YOLO-format dataset
2. Clone [YOLOv5](https://github.com/ultralytics/yolov5) and train:
   ```bash
   git clone https://github.com/ultralytics/yolov5
   cd yolov5
   pip install -r requirements.txt
   python train.py --data your_data.yaml --weights yolov5s.pt --epochs 100
   ```
3. Place `best.pt` in `models/weights/` and run:
   ```bash
   python detect.py --weights models/weights/best.pt --source webcam
   ```

---

## COCO Classes

The system detects all 80 COCO classes including: person, bicycle, car, motorcycle, bus, truck, cat, dog, bird, bottle, chair, laptop, cell phone, and more. See `utils/visualization.py` for the full list.

---

## Screenshots

> Place annotated detection screenshots in `assets/` for your portfolio.

```
assets/
├── webcam_detection.jpg
├── image_detection.jpg
└── batch_results.jpg
```

---

## Performance

Performance varies by hardware. Use `benchmark.py` to measure on your system:

```bash
python benchmark.py --models yolov5n yolov5s --frames 100
```

Example output on CPU (Intel, measured via `benchmark.py --models yolov5n --frames 10`):

| Model | Device | Avg FPS | Avg Latency |
|-------|--------|---------|-------------|
| yolov5n | cpu | ~5.8 | ~171 ms |

Run `python benchmark.py` on your hardware for accurate numbers.

---

## Future Improvements

- [ ] TensorRT optimization for NVIDIA edge deployment
- [ ] Multi-camera support
- [ ] REST API for remote inference
- [ ] Web-based UI with Streamlit or Gradio
- [ ] Object tracking (DeepSORT / ByteTrack)
- [ ] Region-of-interest (ROI) filtering
- [ ] Alert system for specific class detection

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

- [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) — Object detection model
- [OpenCV](https://opencv.org/) — Computer vision library
- [PyTorch](https://pytorch.org/) — Deep learning framework
- [COCO Dataset](https://cocodataset.org/) — Training data
