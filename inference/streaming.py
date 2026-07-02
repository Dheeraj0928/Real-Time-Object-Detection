"""Streaming inference for webcam and video sources."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from inference.detector import Detector
from rtod_utils.config import Config
from rtod_utils.detection_log import DetectionLogger
from rtod_utils.fps import FPSCounter
from rtod_utils.video import ThreadSafeVideoCapture, VideoWriter, open_capture
from rtod_utils.visualization import Detection, draw_detections, draw_hud

logger = logging.getLogger("rtod")


class StreamProcessor:
    """Process webcam or video streams with real-time detection."""

    def __init__(self, detector: Detector, config: Config) -> None:
        self._detector = detector
        self._config = config
        self._fps_counter = FPSCounter()
        self._det_logger: DetectionLogger | None = None
        self._video_writer: VideoWriter | None = None
        self._frame_id = 0

    def _init_logger(self, source_name: str) -> None:
        if self._config.output.save_detections:
            self._det_logger = DetectionLogger(
                self._config.output_dir,
                self._config.output.detection_format,
            )

    def _init_writer(self, fps: float, frame_size: tuple[int, int]) -> None:
        if not self._config.output.save_video:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self._config.output_dir / f"output_{timestamp}.mp4"
        self._video_writer = VideoWriter(
            out_path,
            fps,
            frame_size,
            self._config.output.video_codec,
        )

    def _process_frame(
        self,
        frame: np.ndarray,
        source_name: str,
        show: bool = True,
    ) -> np.ndarray:
        """Run detection on a single frame and optionally display."""
        detections, inference_ms = self._detector.detect(frame)
        metrics = self._fps_counter.tick(inference_ms)

        annotated = draw_detections(frame, detections, self._config.display)
        annotated = draw_hud(annotated, metrics, len(detections), self._config.display)

        if self._det_logger:
            self._det_logger.log(detections, source_name, self._frame_id)
        if self._video_writer:
            self._video_writer.write(annotated)

        self._frame_id += 1

        if show:
            cv2.imshow(self._config.display.window_name, annotated)

        return annotated

    def run_webcam(self, index: int | None = None, show: bool = True) -> None:
        """Run real-time detection on webcam feed."""
        cam_index = index if index is not None else self._config.sources.webcam_index
        source_name = f"webcam_{cam_index}"
        self._init_logger(source_name)

        capture = open_capture(
            cam_index,
            threaded=True,
            buffer_size=self._config.performance.capture_buffer_size,
        )
        assert isinstance(capture, ThreadSafeVideoCapture)

        writer_initialized = False
        logger.info("Starting webcam detection. Press 'q' to quit.")

        try:
            while capture.is_opened:
                frame = capture.read()
                if frame is None:
                    continue

                if not writer_initialized and self._config.output.save_video:
                    h, w = frame.shape[:2]
                    self._init_writer(capture.fps, (w, h))
                    writer_initialized = True

                self._process_frame(frame, source_name, show=show)

                if show and cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            capture.stop()
            self._cleanup()

    def run_video(self, video_path: str | Path, show: bool = True) -> None:
        """Run detection on a video file."""
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path}")

        source_name = path.name
        self._init_logger(source_name)

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._init_writer(fps, (w, h))

        logger.info("Processing video: %s", path)
        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                self._process_frame(frame, source_name, show=show)
                if show and cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            self._cleanup()

    def _cleanup(self) -> None:
        if self._video_writer:
            self._video_writer.release()
            self._video_writer = None
        if self._det_logger:
            self._det_logger.save()
            self._det_logger = None
        cv2.destroyAllWindows()
        logger.info("Stream processing complete. Processed %d frames.", self._frame_id)
