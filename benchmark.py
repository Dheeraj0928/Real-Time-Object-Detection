#!/usr/bin/env python3
"""
Performance benchmarking script for Real-Time Object Detection.

Measures inference latency, FPS, and memory usage across model variants.
Results are saved to outputs/benchmark_results.csv.

Usage:
    python benchmark.py
    python benchmark.py --models yolov5n yolov5s --frames 100
    python benchmark.py --device cpu
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from rtod_utils.config import load_config, PROJECT_ROOT
from rtod_utils.logger import setup_logger


def get_memory_mb() -> float:
    """Return current process memory usage in MB."""
    process = psutil.Process()
    return process.memory_info().rss / (1024 * 1024)


def benchmark_model(
    model_name: str,
    device: str,
    img_size: int,
    num_frames: int,
    warmup: int,
) -> dict:
    """Benchmark a single YOLOv5 model variant."""
    from rtod_models.loader import load_yolov5

    print(f"\nBenchmarking {model_name} on {device}...")

    torch_device = torch.device(device)
    model = load_yolov5(model_name)
    model.to(torch_device)
    model.eval()

    dummy = np.random.randint(0, 255, (img_size, img_size, 3), dtype=np.uint8)

    for _ in range(warmup):
        model(dummy)

    mem_before = get_memory_mb()
    times: list[float] = []

    for _ in range(num_frames):
        start = time.perf_counter()
        model(dummy)
        if torch_device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)

    mem_after = get_memory_mb()

    avg_ms = sum(times) / len(times)
    min_ms = min(times)
    max_ms = max(times)
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0

    return {
        "model": model_name,
        "device": device,
        "img_size": img_size,
        "frames": num_frames,
        "avg_latency_ms": round(avg_ms, 2),
        "min_latency_ms": round(min_ms, 2),
        "max_latency_ms": round(max_ms, 2),
        "avg_fps": round(fps, 2),
        "memory_mb": round(mem_after - mem_before, 1),
        "total_memory_mb": round(mem_after, 1),
        "timestamp": datetime.now().isoformat(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark YOLOv5 models")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["yolov5n", "yolov5s", "yolov5m"],
        choices=["yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x"],
    )
    parser.add_argument("--frames", type=int, default=50, help="Frames per model")
    parser.add_argument("--warmup", type=int, default=5, help="Warmup frames")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    config = load_config()
    logger = setup_logger(config)

    if args.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    logger.info("Benchmark | Device: %s | Frames: %d | Image size: %d", device, args.frames, args.img_size)
    print(f"Device: {device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    results = []
    for model_name in args.models:
        try:
            result = benchmark_model(model_name, device, args.img_size, args.frames, args.warmup)
            results.append(result)
            print(
                f"  {model_name}: {result['avg_fps']} FPS | "
                f"{result['avg_latency_ms']} ms avg | "
                f"{result['memory_mb']} MB delta"
            )
        except Exception as exc:
            logger.error("Benchmark failed for %s: %s", model_name, exc)

    if results:
        output_dir = PROJECT_ROOT / "outputs"
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        print(f"\nResults saved to: {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
