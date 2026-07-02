"""Video capture and writer utilities."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger("rtod")


class ThreadSafeVideoCapture:
    """Thread-safe webcam/video capture with latest-frame buffering."""

    def __init__(self, source: int | str, buffer_size: int = 1) -> None:
        self._source = source
        self._buffer_size = buffer_size
        self._cap: cv2.VideoCapture | None = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._stopped = False
        self._thread: threading.Thread | None = None
        self._fps = 30.0
        self._width = 0
        self._height = 0

    def start(self) -> ThreadSafeVideoCapture:
        """Open capture and start background reader thread."""
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open video source: {self._source}")

        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, self._buffer_size)
        self._fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._width = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self._stopped = False
        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()
        logger.info("Video capture started: %s (%dx%d @ %.1f fps)", self._source, self._width, self._height, self._fps)
        return self

    def _update(self) -> None:
        while not self._stopped and self._cap is not None:
            ret, frame = self._cap.read()
            if not ret:
                if isinstance(self._source, str):
                    self._stopped = True
                else:
                    time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame

    def read(self) -> np.ndarray | None:
        """Return the latest frame."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def fps(self) -> float:
        return self._fps

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened() and not self._stopped

    def stop(self) -> None:
        """Release capture resources."""
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.info("Video capture stopped: %s", self._source)


class VideoWriter:
    """Wrapper for OpenCV VideoWriter with auto path creation."""

    def __init__(
        self,
        output_path: Path,
        fps: float,
        frame_size: tuple[int, int],
        codec: str = "mp4v",
    ) -> None:
        self._path = output_path
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*codec)
        self._writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {output_path}")
        logger.info("Video writer started: %s", output_path)

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def release(self) -> None:
        self._writer.release()
        logger.info("Video writer released: %s", self._path)


def open_capture(source: int | str, threaded: bool = False, buffer_size: int = 1) -> cv2.VideoCapture | ThreadSafeVideoCapture:
    """Open a video capture, optionally thread-safe for webcam."""
    if threaded:
        return ThreadSafeVideoCapture(source, buffer_size).start()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {source}")
    return cap


def get_image_paths(folder: Path) -> list[Path]:
    """Collect image file paths from a folder."""
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}
    paths = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
    return paths
