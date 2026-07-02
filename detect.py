#!/usr/bin/env python3
"""
Real-Time Object Detection - CLI Entry Point

Usage:
    python detect.py --source webcam
    python detect.py --source image --path assets/sample.jpg
    python detect.py --source video --path video.mp4
    python detect.py --source folder --path images/
    python detect.py --model yolov5m --conf 0.5 --iou 0.4
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import cv2

from inference.batch import BatchProcessor
from inference.detector import Detector
from inference.streaming import StreamProcessor
from rtod_utils.config import load_config, PROJECT_ROOT
from rtod_utils.logger import setup_logger
from rtod_utils.visualization import draw_detections, draw_hud
from rtod_utils.fps import FPSCounter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-Time Object Detection with YOLOv5",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config", "-c",
        type=str,
        default=None,
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--source", "-s",
        type=str,
        choices=["webcam", "image", "video", "folder"],
        default="webcam",
        help="Input source type",
    )
    parser.add_argument(
        "--path", "-p",
        type=str,
        default=None,
        help="Path to image, video, or folder (required for image/video/folder)",
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        choices=["yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x"],
        help="YOLOv5 model variant",
    )
    parser.add_argument(
        "--weights", "-w",
        type=str,
        default=None,
        help="Path to custom .pt weights file",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold (0.0 - 1.0)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=None,
        help="IOU threshold for NMS (0.0 - 1.0)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device: auto, cpu, cuda, 0, 1, ...",
    )
    parser.add_argument(
        "--classes",
        type=str,
        default=None,
        help="Comma-separated class indices to detect (e.g. '0,2,5')",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Inference image size",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Disable display window",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving outputs",
    )
    parser.add_argument(
        "--webcam",
        type=int,
        default=None,
        help="Webcam index (default: 0)",
    )
    parser.add_argument(
        "--export-onnx",
        type=str,
        default=None,
        metavar="PATH",
        help="Export model to ONNX and exit",
    )
    parser.add_argument(
        "--export-torchscript",
        type=str,
        default=None,
        metavar="PATH",
        help="Export model to TorchScript and exit",
    )
    return parser


def apply_cli_overrides(args: argparse.Namespace) -> dict:
    """Build config overrides from CLI arguments."""
    overrides: dict = {}

    if args.model or args.weights or args.device or args.img_size is not None:
        overrides["model"] = {}
        if args.model:
            overrides["model"]["name"] = args.model
        if args.weights:
            overrides["model"]["weights"] = args.weights
        if args.device:
            overrides["model"]["device"] = args.device
        if args.img_size is not None:
            overrides["model"]["img_size"] = args.img_size

    if args.conf is not None or args.iou is not None or args.classes:
        overrides["inference"] = {}
        if args.conf is not None:
            overrides["inference"]["conf_threshold"] = args.conf
        if args.iou is not None:
            overrides["inference"]["iou_threshold"] = args.iou
        if args.classes:
            overrides["inference"]["classes"] = [int(c.strip()) for c in args.classes.split(",")]

    if args.no_save:
        overrides["output"] = {
            "save_images": False,
            "save_video": False,
            "save_detections": False,
        }

    if args.webcam is not None:
        overrides["sources"] = {"webcam_index": args.webcam}

    return overrides


def run_image(detector: Detector, config, image_path: Path, show: bool) -> None:
    """Run detection on a single image."""
    frame, detections, inference_ms = detector.detect_image(image_path)
    metrics = FPSCounter().tick(inference_ms)

    annotated = draw_detections(frame, detections, config.display)
    annotated = draw_hud(annotated, metrics, len(detections), config.display)

    if config.output.save_images:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = config.output_dir / f"det_{timestamp}_{image_path.name}"
        cv2.imwrite(str(out_path), annotated)
        print(f"Saved: {out_path}")

    if show:
        cv2.imshow(config.display.window_name, annotated)
        print(f"Detections: {len(detections)} | Latency: {inference_ms:.1f} ms")
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.source in ("image", "video", "folder") and not args.path:
        parser.error(f"--path is required for source '{args.source}'")

    overrides = apply_cli_overrides(args)
    config = load_config(args.config, overrides)
    logger = setup_logger(config)
    show = not args.no_show

    logger.info("Real-Time Object Detection starting...")
    logger.info("Source: %s | Model: %s", args.source, config.model.name)

    detector = Detector(config)

    try:
        detector.load()
    except Exception as exc:
        logger.error("Failed to load model: %s", exc)
        return 1

    if args.export_onnx:
        from rtod_utils.export import export_onnx
        export_onnx(detector.model.model, config, Path(args.export_onnx))
        return 0

    if args.export_torchscript:
        from rtod_utils.export import export_torchscript
        export_torchscript(detector.model.model, config, Path(args.export_torchscript))
        return 0

    try:
        if args.source == "webcam":
            processor = StreamProcessor(detector, config)
            processor.run_webcam(show=show)

        elif args.source == "video":
            processor = StreamProcessor(detector, config)
            processor.run_video(args.path, show=show)

        elif args.source == "image":
            run_image(detector, config, Path(args.path), show)

        elif args.source == "folder":
            processor = BatchProcessor(detector, config)
            processor.run(args.path, show=show)

    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as exc:
        logger.error("Error during detection: %s", exc)
        return 1

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
