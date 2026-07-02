"""YOLOv5 model loader with GPU/CPU fallback."""

from __future__ import annotations

import logging
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

import torch

from rtod_utils.config import Config, PROJECT_ROOT

logger = logging.getLogger("rtod")

# PyTorch 2.6+ defaults weights_only=True; YOLOv5 v7.0 checkpoints require False.
_original_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)


torch.load = _torch_load_compat

SUPPORTED_MODELS = ("yolov5n", "yolov5s", "yolov5m", "yolov5l", "yolov5x")
YOLOV5_REPO = PROJECT_ROOT / "vendor" / "yolov5"
YOLOV5_TAG = "v7.0"
YOLOV5_REPO_URL = "https://github.com/ultralytics/yolov5.git"


def resolve_device(device_str: str) -> torch.device:
    """Resolve device string to torch.device with CPU fallback."""
    if device_str == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    if device_str.startswith("cuda") and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available. Falling back to CPU.")
        return torch.device("cpu")

    return torch.device(device_str)


def ensure_yolov5_repo() -> Path:
    """Ensure YOLOv5 v7.0 source is available locally."""
    if YOLOV5_REPO.exists() and (YOLOV5_REPO / "hubconf.py").exists():
        return YOLOV5_REPO

    logger.info("Cloning YOLOv5 %s into %s ...", YOLOV5_TAG, YOLOV5_REPO)
    YOLOV5_REPO.parent.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            "git", "clone",
            "--branch", YOLOV5_TAG,
            "--depth", "1",
            YOLOV5_REPO_URL,
            str(YOLOV5_REPO),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    logger.info("YOLOv5 repository ready.")
    return YOLOV5_REPO


@contextmanager
def yolov5_hub_context(repo_dir: Path):
    """
    Temporarily prioritize YOLOv5 repo on sys.path so its internal
    `models` package does not conflict with other project modules.
    """
    repo_str = str(repo_dir)
    inserted = False
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
        inserted = True
    try:
        yield
    finally:
        if inserted:
            sys.path.remove(repo_str)
        for module_name in list(sys.modules):
            if module_name == "models" or module_name.startswith("models."):
                del sys.modules[module_name]


def load_yolov5(model_name: str, weights_path: str | None = None, pretrained: bool = True):
    """Load a YOLOv5 model variant from the local v7.0 repository."""
    repo_dir = ensure_yolov5_repo()
    with yolov5_hub_context(repo_dir):
        if weights_path:
            return torch.hub.load(
                str(repo_dir), "custom", path=weights_path,
                source="local", force_reload=False,
            )
        return torch.hub.load(
            str(repo_dir), model_name, pretrained=pretrained,
            source="local", force_reload=False,
        )


class ModelLoader:
    """Load and configure YOLOv5 models from local v7.0 source."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._model = None
        self._device = resolve_device(config.model.device)

    @property
    def model(self):
        if self._model is None:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self._model

    @property
    def device(self) -> torch.device:
        return self._device

    def load(self):
        """Load YOLOv5 model from local hub or custom weights."""
        model_cfg = self._config.model
        logger.info("Loading model on device: %s", self._device)

        if model_cfg.weights:
            weights_path = Path(model_cfg.weights)
            if not weights_path.is_absolute():
                weights_path = PROJECT_ROOT / weights_path
            if not weights_path.exists():
                raise FileNotFoundError(f"Custom weights not found: {weights_path}")
            logger.info("Loading custom weights: %s", weights_path)
            self._model = load_yolov5("custom", str(weights_path))
        else:
            model_name = model_cfg.name.lower()
            if model_name not in SUPPORTED_MODELS:
                raise ValueError(
                    f"Unsupported model '{model_name}'. "
                    f"Choose from: {', '.join(SUPPORTED_MODELS)}"
                )
            logger.info("Loading pretrained model: %s", model_name)
            self._model = load_yolov5(model_name)

        self._model.to(self._device)
        self._model.eval()

        if model_cfg.half and self._device.type == "cuda":
            self._model.half()
            logger.info("Enabled FP16 inference.")

        self._apply_inference_settings()
        logger.info("Model loaded successfully: %s", model_cfg.name)
        return self._model

    def _apply_inference_settings(self) -> None:
        """Apply confidence, IOU, and class filter settings to model."""
        inf = self._config.inference
        self._model.conf = inf.conf_threshold
        self._model.iou = inf.iou_threshold
        self._model.max_det = inf.max_detections
        self._model.agnostic = inf.agnostic_nms
        if inf.classes is not None:
            self._model.classes = inf.classes

    def update_thresholds(self, conf: float | None = None, iou: float | None = None) -> None:
        """Update confidence and IOU thresholds at runtime."""
        if self._model is None:
            return
        if conf is not None:
            self._model.conf = conf
            self._config.inference.conf_threshold = conf
        if iou is not None:
            self._model.iou = iou
            self._config.inference.iou_threshold = iou

    def update_classes(self, classes: list[int] | None) -> None:
        """Update class filter at runtime."""
        if self._model is None:
            return
        self._model.classes = classes
        self._config.inference.classes = classes
