"""CPU inference and Grad-CAM for checkpoints produced by notebooks/train.py.

Instantiate LeafPredictor once and reuse predict(image). Paths default to the
working directory's models folder. Loading never downloads weights. Confidence
is a softmax probability, not calibrated diagnostic certainty; Grad-CAM shows
model attention, not a lesion mask. Only load checkpoints from trusted sources.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path
from typing import TypedDict

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms

ARCH = "mobilenet_v3_small"
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# Functional syntax preserves the public JSON-style key "class".
ClassPrediction = TypedDict("ClassPrediction", {"class": str, "prob": float})


class PredictionResult(TypedDict):
    predicted_class: str
    confidence: float
    top3_predictions: list[ClassPrediction]
    gradcam_overlay: Image.Image


def _validate_metadata(checkpoint: object, class_names: object) -> dict:
    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must be a training checkpoint dictionary")
    required = {"model_state_dict", "class_names", "arch", "image_size", "mean", "std"}
    missing = required - checkpoint.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing fields: {', '.join(sorted(missing))}")
    if (not isinstance(class_names, list) or not class_names
            or not all(isinstance(name, str) and name.strip() for name in class_names)
            or len(set(class_names)) != len(class_names)):
        raise ValueError("class_names.json must contain a nonempty list of unique class names")
    if checkpoint["class_names"] != class_names:
        raise ValueError("Checkpoint and JSON class names must match exactly, including order")
    if checkpoint["arch"] != ARCH:
        raise ValueError(f"Unsupported architecture; expected {ARCH}")
    if type(checkpoint["image_size"]) is not int or checkpoint["image_size"] != IMAGE_SIZE:
        raise ValueError(f"Expected image_size={IMAGE_SIZE}")
    for key, expected in (("mean", MEAN), ("std", STD)):
        values = checkpoint[key]
        if (not isinstance(values, (list, tuple)) or len(values) != 3
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)
                or not np.allclose(values, expected, rtol=0, atol=1e-7)):
            raise ValueError(f"Checkpoint {key} must match training's ImageNet normalization")
    if not isinstance(checkpoint["model_state_dict"], dict):
        raise ValueError("model_state_dict must be a state dictionary")
    return checkpoint


def _compute_gradcam(
    model: nn.Module, target: nn.Module, tensor: torch.Tensor,
) -> tuple[torch.Tensor, np.ndarray]:
    """Return CPU probabilities and a normalized input-size CAM for one image."""
    captured = {}
    tensor_handles = []

    def capture_gradient(gradient):
        captured["gradient"] = gradient.detach().clone()

    def capture_activation(_module, _inputs, output):
        if not isinstance(output, torch.Tensor) or not output.requires_grad:
            raise RuntimeError("Target convolution must produce a differentiable tensor")
        captured["activation"] = output.detach().clone()
        tensor_handles.append(output.register_hook(capture_gradient))

    handle = target.register_forward_hook(capture_activation)
    try:
        # Re-enable autograd even when the caller uses no_grad/inference_mode.
        with torch.inference_mode(False), torch.enable_grad():
            inputs = tensor.detach().clone().requires_grad_(True)
            model.zero_grad(set_to_none=True)
            logits = model(inputs)
            if logits.ndim != 2 or logits.shape[0] != 1 or not torch.isfinite(logits).all():
                raise RuntimeError("Model returned invalid classification logits")
            predicted = int(logits.argmax(dim=1).item())
            logits[0, predicted].backward()
            if "activation" not in captured or "gradient" not in captured:
                raise RuntimeError("Grad-CAM hooks did not capture activations and gradients")
            activation, gradient = captured["activation"], captured["gradient"]
            if not torch.isfinite(activation).all() or not torch.isfinite(gradient).all():
                raise RuntimeError("Grad-CAM activations or gradients are not finite")
            weights = gradient.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activation).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, size=inputs.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam[0, 0].detach().cpu().numpy().copy()
            cam -= cam.min()
            maximum = float(cam.max())
            if maximum > 0:
                cam /= maximum
            probabilities = logits.softmax(dim=1)[0].detach().cpu()
            return probabilities, cam
    finally:
        handle.remove()
        for tensor_handle in tensor_handles:
            tensor_handle.remove()
        captured.clear()
        model.zero_grad(set_to_none=True)


def _blend_heatmap(image: Image.Image, cam: np.ndarray, alpha: float) -> Image.Image:
    rgb = np.array(image, dtype=np.uint8, copy=True)
    if alpha == 0 or not np.any(cam > 0):
        return Image.fromarray(rgb)
    resized = cv2.resize(cam, image.size, interpolation=cv2.INTER_LINEAR)
    heatmap = cv2.applyColorMap(np.rint(resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    blended = (1 - alpha) * rgb.astype(np.float32) + alpha * heatmap.astype(np.float32)
    return Image.fromarray(np.rint(blended).clip(0, 255).astype(np.uint8))


class LeafPredictor:
    """Load once on CPU; serialize predictions to avoid overlapping model hooks."""

    def __init__(
        self,
        checkpoint_path: str | Path = "models/best_model.pt",
        class_names_path: str | Path = "models/class_names.json",
    ) -> None:
        checkpoint_path, class_names_path = Path(checkpoint_path), Path(class_names_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        if not class_names_path.is_file():
            raise FileNotFoundError(f"Class names not found: {class_names_path}")
        class_names = json.loads(class_names_path.read_text(encoding="utf-8"))
        checkpoint = _validate_metadata(
            torch.load(checkpoint_path, map_location="cpu", weights_only=True), class_names,
        )
        # Model initialization must not disturb the application's random state.
        with torch.inference_mode(False), torch.random.fork_rng(devices=[]):
            model = models.mobilenet_v3_small(weights=None)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(class_names))
            for module in model.modules():
                if isinstance(module, (nn.ReLU, nn.Hardswish, nn.Hardsigmoid)):
                    module.inplace = False
            try:
                model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            except RuntimeError as exc:
                raise ValueError(f"Checkpoint weights do not match architecture/classes: {exc}") from exc
        for name, value in model.state_dict().items():
            if not torch.isfinite(value).all():
                raise ValueError(f"Checkpoint contains nonfinite values: {name}")
        self.model = model.cpu().eval().requires_grad_(False)
        self.class_names = tuple(class_names)
        self._target = next(module for module in reversed(list(model.modules()))
                            if isinstance(module, nn.Conv2d))
        self._transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(checkpoint["mean"], checkpoint["std"]),
        ])
        self._lock = threading.Lock()

    def predict(
        self, image: Image.Image, *, overlay_alpha: float = 0.4,
    ) -> PredictionResult:
        """Return the predicted class, probabilities, and original-size RGB CAM.

        Input must be a nonempty PIL RGB image; probabilities are in [0, 1].
        A spatially constant or zero CAM produces an unchanged image.
        """
        if not isinstance(image, Image.Image) or image.mode != "RGB":
            raise TypeError("image must be a PIL RGB image")
        if min(image.size) < 1:
            raise ValueError("image must not be empty")
        if not math.isfinite(overlay_alpha) or not 0 <= overlay_alpha <= 1:
            raise ValueError("overlay_alpha must be finite and between 0 and 1")
        with self._lock, torch.inference_mode(False):
            self.model.eval()
            tensor = self._transform(image).unsqueeze(0)
            probabilities, cam = _compute_gradcam(self.model, self._target, tensor)
            indices = torch.argsort(probabilities, descending=True, stable=True)
            top = [{"class": self.class_names[int(index)], "prob": float(probabilities[index])}
                   for index in indices[:min(3, len(self.class_names))]]
            return {
                "predicted_class": top[0]["class"],
                "confidence": top[0]["prob"],
                "top3_predictions": top,
                "gradcam_overlay": _blend_heatmap(image, cam, overlay_alpha),
            }
