"""Model export utilities for ONNX and TorchScript."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

from rtod_utils.config import Config

logger = logging.getLogger("rtod")


def export_onnx(model: torch.nn.Module, config: Config, output_path: Path) -> Path:
    """Export YOLOv5 model to ONNX format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img_size = config.model.img_size
    dummy_input = torch.zeros(1, 3, img_size, img_size)

    device = next(model.parameters()).device
    dummy_input = dummy_input.to(device)
    model.eval()

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        opset_version=config.export.onnx_opset,
        input_names=["images"],
        output_names=["output"],
        dynamic_axes={
            "images": {0: "batch"},
            "output": {0: "batch"},
        },
    )
    logger.info("ONNX model exported to %s", output_path)

    if config.export.simplify_onnx:
        try:
            import onnx
            from onnxsim import simplify

            onnx_model = onnx.load(str(output_path))
            simplified, check = simplify(onnx_model)
            if check:
                onnx.save(simplified, str(output_path))
                logger.info("ONNX model simplified successfully.")
            else:
                logger.warning("ONNX simplification check failed; keeping original.")
        except ImportError:
            logger.warning("onnxsim not installed; skipping ONNX simplification.")

    return output_path


def export_torchscript(model: torch.nn.Module, config: Config, output_path: Path) -> Path:
    """Export YOLOv5 model to TorchScript format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    img_size = config.model.img_size
    dummy_input = torch.zeros(1, 3, img_size, img_size)

    device = next(model.parameters()).device
    dummy_input = dummy_input.to(device)
    model.eval()

    traced = torch.jit.trace(model, dummy_input)
    traced.save(str(output_path))
    logger.info("TorchScript model exported to %s", output_path)
    return output_path
