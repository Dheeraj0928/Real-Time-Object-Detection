#!/usr/bin/env python3
"""
Real-Time Object Detection - Interactive Application

Interactive OpenCV-based UI with live controls:
  - Confidence / IOU sliders
  - Toggle labels / confidence display
  - Screenshot save
  - Video recording
  - Fullscreen mode

Keyboard shortcuts:
  q / ESC  - Quit
  s        - Save screenshot
  r        - Toggle video recording
  f        - Toggle fullscreen
  l        - Toggle labels
  c        - Toggle confidence scores
  h        - Toggle HUD overlay
"""

from __future__ import annotations

import sys
import time
from datetime import datetime

import cv2
import numpy as np

from inference.detector import Detector
from inference.streaming import StreamProcessor
from rtod_utils.config import load_config
from rtod_utils.logger import setup_logger
from rtod_utils.video import ThreadSafeVideoCapture, open_capture, VideoWriter
from rtod_utils.visualization import draw_detections, draw_hud, draw_loading_overlay


class InteractiveApp:
    """Interactive detection application with OpenCV controls."""

    WINDOW = "Real-Time Object Detection"
    PANEL = "Controls"

    def __init__(self, config_path: str | None = None) -> None:
        self._config = load_config(config_path)
        self._logger = setup_logger(self._config)
        self._detector: Detector | None = None
        self._capture: ThreadSafeVideoCapture | None = None
        self._video_writer: VideoWriter | None = None
        self._recording = False
        self._fullscreen = False
        self._show_hud = True
        self._frame_id = 0
        self._fps_times: list[float] = []
        self._last_fps = 0.0
        self._last_latency = 0.0

    def _on_conf_change(self, val: int) -> None:
        conf = val / 100.0
        if self._detector:
            self._detector.update_thresholds(conf=conf)

    def _on_iou_change(self, val: int) -> None:
        iou = val / 100.0
        if self._detector:
            self._detector.update_thresholds(iou=iou)

    def _setup_controls(self) -> None:
        cv2.namedWindow(self.PANEL, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.PANEL, 400, 120)

        conf_init = int(self._config.inference.conf_threshold * 100)
        iou_init = int(self._config.inference.iou_threshold * 100)

        cv2.createTrackbar("Confidence %", self.PANEL, conf_init, 100, self._on_conf_change)
        cv2.createTrackbar("IOU %", self.PANEL, iou_init, 100, self._on_iou_change)

    def _load_model(self) -> None:
        self._logger.info("Loading model: %s", self._config.model.name)
        self._detector = Detector(self._config)
        self._detector.load()
        self._logger.info("Model ready.")

    def _save_screenshot(self, frame: np.ndarray) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        prefix = self._config.output.screenshot_prefix
        path = self._config.output_dir / f"{prefix}_{timestamp}.jpg"
        cv2.imwrite(str(path), frame)
        self._logger.info("Screenshot saved: %s", path)

    def _toggle_recording(self, frame_size: tuple[int, int], fps: float) -> None:
        if self._recording:
            if self._video_writer:
                self._video_writer.release()
                self._video_writer = None
            self._recording = False
            self._logger.info("Recording stopped.")
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = self._config.output_dir / f"recording_{timestamp}.mp4"
            self._video_writer = VideoWriter(path, fps, frame_size, self._config.output.video_codec)
            self._recording = True
            self._logger.info("Recording started: %s", path)

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        prop = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.WINDOW, cv2.WND_PROP_FULLSCREEN, prop)

    def _compute_fps(self, inference_ms: float) -> tuple[float, float]:
        self._fps_times.append(inference_ms)
        if len(self._fps_times) > 30:
            self._fps_times.pop(0)
        avg_ms = sum(self._fps_times) / len(self._fps_times)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        return round(fps, 1), round(inference_ms, 1)

    def run(self, source: int | str = 0) -> None:
        """Run the interactive application."""
        cv2.namedWindow(self.WINDOW, cv2.WINDOW_NORMAL)
        self._setup_controls()

        # Show loading screen
        loading_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.imshow(self.WINDOW, draw_loading_overlay(loading_frame, "Loading YOLOv5 model..."))
        cv2.waitKey(1)

        self._load_model()

        self._capture = open_capture(
            source,
            threaded=True,
            buffer_size=self._config.performance.capture_buffer_size,
        )
        assert isinstance(self._capture, ThreadSafeVideoCapture)

        self._logger.info("Interactive app started. Press 'h' for help.")

        help_lines = [
            "q/ESC: Quit | s: Screenshot | r: Record",
            "f: Fullscreen | l: Labels | c: Confidence | h: HUD",
        ]

        try:
            while self._capture.is_opened:
                frame = self._capture.read()
                if frame is None:
                    time.sleep(0.01)
                    continue

                start = time.perf_counter()
                detections, inference_ms = self._detector.detect(frame)
                fps, latency = self._compute_fps(inference_ms)

                annotated = draw_detections(frame, detections, self._config.display)

                if self._show_hud:
                    from rtod_utils.fps import PerformanceMetrics
                    metrics = PerformanceMetrics(fps=fps, latency_ms=latency, frame_count=self._frame_id)
                    annotated = draw_hud(annotated, metrics, len(detections), self._config.display, help_lines)

                if self._recording and self._video_writer:
                    self._video_writer.write(annotated)

                cv2.imshow(self.WINDOW, annotated)
                self._frame_id += 1

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("s"):
                    self._save_screenshot(annotated)
                elif key == ord("r"):
                    h, w = frame.shape[:2]
                    self._toggle_recording((w, h), self._capture.fps)
                elif key == ord("f"):
                    self._toggle_fullscreen()
                elif key == ord("l"):
                    self._config.display.show_labels = not self._config.display.show_labels
                elif key == ord("c"):
                    self._config.display.show_confidence = not self._config.display.show_confidence
                elif key == ord("h"):
                    self._show_hud = not self._show_hud

        except KeyboardInterrupt:
            self._logger.info("Interrupted.")
        finally:
            if self._capture:
                self._capture.stop()
            if self._video_writer:
                self._video_writer.release()
            cv2.destroyAllWindows()
            self._logger.info("Application closed. Processed %d frames.", self._frame_id)


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Interactive Object Detection App")
    parser.add_argument("--config", type=str, default=None, help="Config YAML path")
    parser.add_argument("--source", type=str, default="0", help="Webcam index or video path")
    args = parser.parse_args()

    source: int | str = int(args.source) if args.source.isdigit() else args.source
    app = InteractiveApp(args.config)
    app.run(source)
    return 0


if __name__ == "__main__":
    sys.exit(main())
