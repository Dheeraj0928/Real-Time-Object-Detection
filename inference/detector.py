"""Core detection inference engine."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from rtod_models.loader import ModelLoader
from rtod_utils.config import Config
from rtod_utils.visualization import Detection, get_class_name

logger = logging.getLogger("rtod")


def parse_results(results, class_filter: list[int] | None = None) -> list[Detection]:
    """Parse YOLOv5 results into Detection objects."""
    detections: list[Detection] = []
    df = results.pandas().xyxy[0]

    for _, row in df.iterrows():
        class_id = int(row["class"])
        if class_filter is not None and class_id not in class_filter:
            continue
        detections.append(
            Detection(
                class_id=class_id,
                class_name=get_class_name(class_id),
                confidence=float(row["confidence"]),
                bbox=(
                    int(row["xmin"]),
                    int(row["ymin"]),
                    int(row["xmax"]),
                    int(row["ymax"]),
                ),
            )
        )
    return detections


class Detector:
    """YOLOv5 detection pipeline."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._loader = ModelLoader(config)
        self._model = None
        self._warmed_up = False

    @property
    def model(self):
        return self._loader.model

    @property
    def device(self) -> torch.device:
        return self._loader.device

    def load(self) -> None:
        """Load model and run warmup."""
        self._model = self._loader.load()
        self._warmup()

    def _warmup(self) -> None:
        """Run warmup inference passes."""
        if self._warmed_up or self._model is None:
            return
        img_size = self._config.model.img_size
        dummy = np.zeros((img_size, img_size, 3), dtype=np.uint8)
        warmup_frames = self._config.performance.warmup_frames
        logger.info("Warming up model (%d frames)...", warmup_frames)
        for _ in range(warmup_frames):
            self._model(dummy)
        self._warmed_up = True
        logger.info("Warmup complete.")

    def detect(self, frame: np.ndarray) -> tuple[list[Detection], float]:
        """
        Run detection on a single frame.

        Returns:
            Tuple of (detections, inference_time_ms).
        """
        start = time.perf_counter()
        results = self._model(frame)
        inference_ms = (time.perf_counter() - start) * 1000
        detections = parse_results(results, self._config.inference.classes)
        return detections, inference_ms

    def detect_image(self, image_path: Path) -> tuple[np.ndarray, list[Detection], float]:
        """Detect objects in a single image file."""
        frame = cv2.imread(str(image_path))
        if frame is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")
        detections, inference_ms = self.detect(frame)
        return frame, detections, inference_ms

    def detect_batch(self, image_paths: list[Path]) -> list[tuple[Path, np.ndarray, list[Detection], float]]:
        """Run batch detection on multiple images."""
        results = []
        for path in image_paths:
            try:
                frame, detections, inference_ms = self.detect_image(path)
                results.append((path, frame, detections, inference_ms))
            except Exception as exc:
                logger.error("Failed to process %s: %s", path, exc)
        return results

    def update_thresholds(self, conf: float | None = None, iou: float | None = None) -> None:
        self._loader.update_thresholds(conf, iou)

    def update_classes(self, classes: list[int] | None) -> None:
        self._loader.update_classes(classes)
