"""Configuration management."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass
class ModelConfig:
    name: str = "yolov5s"
    weights: str | None = None
    device: str = "auto"
    img_size: int = 640
    half: bool = False


@dataclass
class InferenceConfig:
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 300
    classes: list[int] | None = None
    agnostic_nms: bool = False


@dataclass
class DisplayConfig:
    show_labels: bool = True
    show_confidence: bool = True
    line_thickness: int = 2
    font_scale: float = 0.6
    box_color: list[int] = field(default_factory=lambda: [0, 255, 0])
    text_color: list[int] = field(default_factory=lambda: [255, 255, 255])
    show_fps: bool = True
    show_count: bool = True
    show_latency: bool = True
    window_name: str = "Real-Time Object Detection"


@dataclass
class SourcesConfig:
    webcam_index: int = 0
    video_path: str | None = None
    image_path: str | None = None
    folder_path: str | None = None


@dataclass
class OutputConfig:
    save_dir: str = "outputs"
    save_images: bool = True
    save_video: bool = True
    save_detections: bool = True
    detection_format: str = "csv"
    screenshot_prefix: str = "screenshot"
    video_codec: str = "mp4v"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_file: str = "outputs/detection.log"
    console: bool = True


@dataclass
class PerformanceConfig:
    warmup_frames: int = 5
    batch_size: int = 1
    num_threads: int = 4
    capture_buffer_size: int = 1


@dataclass
class ExportConfig:
    onnx_opset: int = 12
    simplify_onnx: bool = True


@dataclass
class Config:
    """Top-level application configuration."""

    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    display: DisplayConfig = field(default_factory=DisplayConfig)
    sources: SourcesConfig = field(default_factory=SourcesConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    performance: PerformanceConfig = field(default_factory=PerformanceConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    @property
    def output_dir(self) -> Path:
        path = Path(self.output.save_dir)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.mkdir(parents=True, exist_ok=True)
        return path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return cls(
            model=ModelConfig(**data.get("model", {})),
            inference=InferenceConfig(**data.get("inference", {})),
            display=DisplayConfig(**data.get("display", {})),
            sources=SourcesConfig(**data.get("sources", {})),
            output=OutputConfig(**data.get("output", {})),
            logging=LoggingConfig(**data.get("logging", {})),
            performance=PerformanceConfig(**data.get("performance", {})),
            export=ExportConfig(**data.get("export", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        return asdict(self)


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    """Load configuration from YAML file with optional overrides."""
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path

    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if overrides:
        data = _deep_merge(data, overrides)

    return Config.from_dict(data)
