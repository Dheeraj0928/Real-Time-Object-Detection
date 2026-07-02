"""Detection logging and result export utilities."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime
from pathlib import Path

from rtod_utils.visualization import Detection

logger = logging.getLogger("rtod")


class DetectionLogger:
    """Log detections to CSV or JSON."""

    def __init__(self, output_dir: Path, fmt: str = "csv") -> None:
        self._output_dir = output_dir
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._fmt = fmt.lower()
        self._records: list[dict] = []
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._file_path = output_dir / f"detections_{timestamp}.{self._fmt}"

    def log(self, detections: list[Detection], source: str, frame_id: int = 0) -> None:
        """Record detections for a frame."""
        for det in detections:
            self._records.append({
                "timestamp": datetime.now().isoformat(),
                "source": source,
                "frame_id": frame_id,
                "class_id": det.class_id,
                "class_name": det.class_name,
                "confidence": round(det.confidence, 4),
                "x1": det.bbox[0],
                "y1": det.bbox[1],
                "x2": det.bbox[2],
                "y2": det.bbox[3],
            })

    def save(self) -> Path:
        """Write accumulated records to disk."""
        if not self._records:
            logger.warning("No detections to save.")
            return self._file_path

        if self._fmt == "json":
            with open(self._file_path, "w", encoding="utf-8") as f:
                json.dump(self._records, f, indent=2)
        else:
            fieldnames = list(self._records[0].keys())
            with open(self._file_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self._records)

        logger.info("Saved %d detection records to %s", len(self._records), self._file_path)
        return self._file_path

    @property
    def record_count(self) -> int:
        return len(self._records)
