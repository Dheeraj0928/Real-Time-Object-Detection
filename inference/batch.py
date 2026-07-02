"""Batch inference for folders of images."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2

from inference.detector import Detector
from rtod_utils.config import Config
from rtod_utils.detection_log import DetectionLogger
from rtod_utils.video import get_image_paths
from rtod_utils.visualization import draw_detections, draw_hud
from rtod_utils.fps import FPSCounter

logger = logging.getLogger("rtod")


class BatchProcessor:
    """Process a folder of images with batch inference."""

    def __init__(self, detector: Detector, config: Config) -> None:
        self._detector = detector
        self._config = config

    def run(self, folder_path: str | Path, show: bool = False) -> list[Path]:
        """Run batch detection on all images in a folder."""
        folder = Path(folder_path)
        if not folder.is_dir():
            raise NotADirectoryError(f"Not a directory: {folder}")

        image_paths = get_image_paths(folder)
        if not image_paths:
            raise FileNotFoundError(f"No images found in: {folder}")

        logger.info("Batch processing %d images from %s", len(image_paths), folder)
        det_logger = DetectionLogger(
            self._config.output_dir,
            self._config.output.detection_format,
        ) if self._config.output.save_detections else None

        fps_counter = FPSCounter()
        saved_paths: list[Path] = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_subdir = self._config.output_dir / f"batch_{timestamp}"
        output_subdir.mkdir(parents=True, exist_ok=True)

        for i, img_path in enumerate(image_paths):
            try:
                frame, detections, inference_ms = self._detector.detect_image(img_path)
                metrics = fps_counter.tick(inference_ms)

                annotated = draw_detections(frame, detections, self._config.display)
                annotated = draw_hud(
                    annotated, metrics, len(detections), self._config.display,
                    extra_lines=[f"Image: {img_path.name}"],
                )

                if self._config.output.save_images:
                    out_path = output_subdir / f"det_{img_path.name}"
                    cv2.imwrite(str(out_path), annotated)
                    saved_paths.append(out_path)

                if det_logger:
                    det_logger.log(detections, str(img_path), i)

                if show:
                    cv2.imshow(self._config.display.window_name, annotated)
                    if cv2.waitKey(0) & 0xFF == ord("q"):
                        break

                logger.info(
                    "[%d/%d] %s: %d detections (%.1f ms)",
                    i + 1, len(image_paths), img_path.name, len(detections), inference_ms,
                )
            except Exception as exc:
                logger.error("Failed to process %s: %s", img_path, exc)

        if det_logger:
            det_logger.save()

        cv2.destroyAllWindows()
        logger.info("Batch complete. Saved %d images to %s", len(saved_paths), output_subdir)
        return saved_paths
