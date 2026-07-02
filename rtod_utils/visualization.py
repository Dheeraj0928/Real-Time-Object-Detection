"""Visualization utilities for drawing detections and overlays."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from rtod_utils.config import DisplayConfig
from rtod_utils.fps import PerformanceMetrics


@dataclass
class Detection:
    """Single object detection result."""

    class_id: int
    class_name: str
    confidence: float
    bbox: tuple[int, int, int, int]  # x1, y1, x2, y2


# COCO class names (80 classes)
COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


def get_class_name(class_id: int) -> str:
    """Return COCO class name for given index."""
    if 0 <= class_id < len(COCO_CLASSES):
        return COCO_CLASSES[class_id]
    return f"class_{class_id}"


def _color_for_class(class_id: int) -> tuple[int, int, int]:
    """Generate a deterministic BGR color for a class."""
    rng = np.random.default_rng(class_id + 42)
    return tuple(int(c) for c in rng.integers(50, 255, size=3))


def draw_detections(
    frame: np.ndarray,
    detections: list[Detection],
    display: DisplayConfig,
) -> np.ndarray:
    """Draw bounding boxes and labels on frame."""
    output = frame.copy()
    thickness = display.line_thickness
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = display.font_scale

    for det in detections:
        x1, y1, x2, y2 = det.bbox
        color = tuple(display.box_color) if display.box_color else _color_for_class(det.class_id)

        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)

        label_parts = []
        if display.show_labels:
            label_parts.append(det.class_name)
        if display.show_confidence:
            label_parts.append(f"{det.confidence:.2f}")

        if label_parts:
            label = " ".join(label_parts)
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            label_y1 = max(y1, text_h + baseline + 4)
            cv2.rectangle(
                output,
                (x1, label_y1 - text_h - baseline - 4),
                (x1 + text_w + 4, label_y1),
                color,
                -1,
            )
            cv2.putText(
                output,
                label,
                (x1 + 2, label_y1 - baseline - 2),
                font,
                font_scale,
                tuple(display.text_color),
                thickness,
                cv2.LINE_AA,
            )

    return output


def draw_hud(
    frame: np.ndarray,
    metrics: PerformanceMetrics,
    detection_count: int,
    display: DisplayConfig,
    extra_lines: list[str] | None = None,
) -> np.ndarray:
    """Draw heads-up display with FPS, latency, and detection count."""
    output = frame.copy()
    lines: list[str] = []

    if display.show_fps:
        lines.append(f"FPS: {metrics.fps}")
    if display.show_latency:
        lines.append(f"Latency: {metrics.latency_ms} ms")
    if display.show_count:
        lines.append(f"Detections: {detection_count}")

    if extra_lines:
        lines.extend(extra_lines)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness = 1
    padding = 8
    line_height = 22
    panel_h = padding * 2 + line_height * len(lines)
    panel_w = 220

    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, output, 0.45, 0, output)

    for i, line in enumerate(lines):
        y = padding + (i + 1) * line_height - 6
        cv2.putText(output, line, (padding, y), font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA)

    return output


def draw_loading_overlay(frame: np.ndarray, message: str = "Loading model...") -> np.ndarray:
    """Draw a loading indicator on frame."""
    output = frame.copy()
    h, w = output.shape[:2]
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, output, 0.4, 0, output)

    font = cv2.FONT_HERSHEY_SIMPLEX
    text_size = cv2.getTextSize(message, font, 0.8, 2)[0]
    x = (w - text_size[0]) // 2
    y = (h + text_size[1]) // 2
    cv2.putText(output, message, (x, y), font, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return output
