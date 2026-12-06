"""Offline CPU checks; synthetic/random-weight results are not model metrics.

Run from the project root when ready:
    .venv/bin/python -m unittest discover -s tests -p 'test_inference.py' -v

Fixtures and checkpoints exist only in temporary directories. No training,
network downloads, real checkpoints, or persisted reports are needed.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score
from torch import nn
from torchvision import models

from src.gradcam import (
    ARCH, IMAGE_SIZE, MEAN, STD, LeafPredictor, _blend_heatmap, _compute_gradcam,
)
from src.severity import _segment_masks, _severity_level, estimate_severity


def synthetic_leaf(radius=0):
    leaf = Image.new("L", (160, 120), 0)
    ImageDraw.Draw(leaf).ellipse((15, 10, 145, 110), fill=255)
    lesion = Image.new("L", leaf.size, 0)
    if radius:
        ImageDraw.Draw(lesion).ellipse(
            (80 - radius, 60 - radius, 80 + radius, 60 + radius), fill=255,
        )
    leaf_mask = np.asarray(leaf) > 0
    lesion_mask = (np.asarray(lesion) > 0) & leaf_mask
    rgb = np.full((120, 160, 3), 255, dtype=np.uint8)
    rgb[leaf_mask] = (45, 150, 55)
    rgb[lesion_mask] = (145, 80, 35)
    return Image.fromarray(rgb), leaf_mask, lesion_mask


def checkpoint_fixture(class_names):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, len(class_names))
        model.eval()
        image = np.array(synthetic_leaf(20)[0].resize((IMAGE_SIZE, IMAGE_SIZE)), copy=True)
        tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        tensor = (tensor - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        with torch.no_grad():
            predictions = model(tensor.unsqueeze(0).repeat(len(class_names), 1, 1, 1)).argmax(1)
    # Computed on synthetic fixtures solely to populate the checkpoint schema.
    fixture_f1 = float(f1_score(list(range(len(class_names))), predictions.tolist(),
                               labels=list(range(len(class_names))), average="macro", zero_division=0))
    return {
        "model_state_dict": model.state_dict(),
        "class_names": list(class_names),
        "arch": ARCH,
        "image_size": IMAGE_SIZE,
        "mean": list(MEAN),
        "std": list(STD),
        "seed": 42,
        "epoch": 1,
        "validation_macro_f1": fixture_f1,
    }


def write_fixture(folder, checkpoint, class_names):
    model_path, names_path = folder / "fixture.pt", folder / "classes.json"
    torch.save(checkpoint, model_path)
    names_path.write_text(json.dumps(class_names), encoding="utf-8")
    return model_path, names_path


def hook_count(model):
    return sum(len(module._forward_hooks) for module in model.modules())


class SeverityTests(unittest.TestCase):
    def test_healthy_leaf(self):
        image, _, _ = synthetic_leaf()
        result = estimate_severity(image)
        self.assertEqual(result["severity_percent"], 0.0)
        self.assertEqual(result["severity_level"], "Low")
        np.testing.assert_array_equal(result["lesion_overlay"], image)

    def test_known_lesion_area_and_overlay(self):
        image, expected_leaf, expected_lesion = synthetic_leaf(20)
        before = np.array(image)
        result = estimate_severity(image)
        expected = 100 * expected_lesion.sum() / expected_leaf.sum()
        # Boundary morphology may change a few pixels; allow 2 percentage points.
        self.assertAlmostEqual(result["severity_percent"], expected, delta=2.0)
        self.assertIsInstance(result["severity_percent"], float)
        self.assertEqual(result["lesion_overlay"].mode, "RGB")
        self.assertEqual(result["lesion_overlay"].size, image.size)
        leaf, lesion = _segment_masks(before)
        self.assertEqual(leaf.dtype, np.dtype(bool))
        self.assertEqual(lesion.dtype, np.dtype(bool))
        self.assertFalse(np.any(lesion & ~leaf))
        overlay = np.array(result["lesion_overlay"])
        np.testing.assert_array_equal(overlay[~lesion], before[~lesion])
        self.assertTrue(np.any(overlay[lesion] != before[lesion]))
        np.testing.assert_array_equal(image, before)

    def test_increasing_area_and_configurable_bands(self):
        values = [estimate_severity(synthetic_leaf(r)[0])["severity_percent"]
                  for r in (0, 10, 20, 30)]
        self.assertTrue(all(left < right for left, right in zip(values, values[1:])))
        result = estimate_severity(synthetic_leaf(20)[0], low_threshold=1, high_threshold=2)
        self.assertEqual(result["severity_level"], "High")

    def test_exact_ui_boundaries(self):
        for percent, expected in ((0, "Low"), (14.999, "Low"), (15, "Moderate"),
                                  (40, "Moderate"), (40.001, "High"), (100, "High")):
            with self.subTest(percent=percent):
                self.assertEqual(_severity_level(percent, 15, 40), expected)
        # Exercise the public function at exact pixel ratios as well.
        image = Image.new("RGB", (10, 10), (45, 150, 55))
        leaf = np.ones((10, 10), dtype=bool)
        for pixels, expected in ((14, "Low"), (15, "Moderate"),
                                  (40, "Moderate"), (41, "High")):
            lesion = np.zeros((10, 10), dtype=bool)
            lesion.flat[:pixels] = True
            with patch("src.severity._segment_masks", return_value=(leaf, lesion)):
                self.assertEqual(estimate_severity(image)["severity_level"], expected)

    def test_uniform_tissue_and_zero_alpha(self):
        for color, expected in (((45, 150, 55), 0), ((145, 80, 35), 100)):
            image = Image.new("RGB", (32, 32), color)
            result = estimate_severity(image, overlay_alpha=0)
            self.assertEqual(result["severity_percent"], expected)
            np.testing.assert_array_equal(result["lesion_overlay"], image)

    def test_blank_and_invalid_inputs(self):
        for color in ("white", "black", "gray"):
            with self.subTest(color=color), self.assertRaises(ValueError):
                estimate_severity(Image.new("RGB", (64, 64), color))
        for invalid in (None, np.zeros((3, 3, 3)), Image.new("L", (10, 10))):
            with self.assertRaises(TypeError):
                estimate_severity(invalid)
        image = synthetic_leaf()[0]
        for kwargs in ({"low_threshold": 50, "high_threshold": 40},
                       {"low_threshold": -1}, {"high_threshold": 101},
                       {"overlay_alpha": 1.1}, {"overlay_alpha": float("nan")},
                       {"low_threshold": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                estimate_severity(image, **kwargs)


class GradCAMMathTests(unittest.TestCase):
    def setUp(self):
        self.model = nn.Sequential(
            nn.Conv2d(1, 1, 1, bias=False), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(1, 2, bias=False),
        ).eval()
        with torch.no_grad():
            self.model[0].weight.fill_(1)
            self.model[-1].weight.copy_(torch.tensor([[2.0], [-1.0]]))
        self.tensor = torch.linspace(0, 1, 16).reshape(1, 1, 4, 4)

    def test_known_cam_and_hook_cleanup(self):
        outputs = []
        observer = self.model[0].register_forward_hook(lambda _m, _i, o: outputs.append(o))
        self.addCleanup(observer.remove)
        initial = hook_count(self.model)
        probabilities, cam = _compute_gradcam(self.model, self.model[0], self.tensor)
        np.testing.assert_allclose(cam, self.tensor[0, 0].numpy(), atol=1e-6)
        torch.testing.assert_close(probabilities, torch.softmax(torch.tensor([1.0, -0.5]), dim=0))
        self.assertEqual(hook_count(self.model), initial)
        self.assertTrue(all(not output._backward_hooks for output in outputs))
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_cleanup_when_forward_fails_after_hook(self):
        outputs = []
        observer = self.model[0].register_forward_hook(lambda _m, _i, o: outputs.append(o))
        self.addCleanup(observer.remove)
        initial = hook_count(self.model)
        with patch.object(self.model[-1], "forward", side_effect=RuntimeError("injected failure")):
            with self.assertRaisesRegex(RuntimeError, "injected failure"):
                _compute_gradcam(self.model, self.model[0], self.tensor)
        self.assertEqual(hook_count(self.model), initial)
        self.assertTrue(all(not output._backward_hooks for output in outputs))
        self.assertTrue(all(parameter.grad is None for parameter in self.model.parameters()))

    def test_zero_cam_and_disabled_grad_contexts(self):
        with torch.no_grad():
            self.model[-1].weight.zero_()
        with torch.inference_mode():
            probabilities, cam = _compute_gradcam(self.model, self.model[0], self.tensor)
        self.assertTrue(np.isfinite(cam).all())
        self.assertFalse(np.any(cam))
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)
        image = synthetic_leaf()[0]
        np.testing.assert_array_equal(_blend_heatmap(image, cam, 0.4), image)


class PredictorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(min(2, cls.previous_threads))
        cls.addClassCleanup(torch.set_num_threads, cls.previous_threads)
        cls.temp = tempfile.TemporaryDirectory(prefix="leaf-inference-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.folder = Path(cls.temp.name)
        cls.names = ["synthetic_a", "synthetic_b", "synthetic_c"]
        cls.checkpoint = checkpoint_fixture(cls.names)
        cls.paths = write_fixture(cls.folder, cls.checkpoint, cls.names)
        cls.predictor = LeafPredictor(*cls.paths)

    def test_cpu_inference_repeatability_and_cleanup(self):
        image = synthetic_leaf(20)[0]
        before = np.array(image)
        predictor = self.predictor
        initial = hook_count(predictor.model)
        with torch.no_grad():
            first = predictor.predict(image)
        with torch.inference_mode():
            second = predictor.predict(image)
        self.assertEqual(first["predicted_class"], second["predicted_class"])
        self.assertAlmostEqual(first["confidence"], second["confidence"], places=7)
        np.testing.assert_array_equal(first["gradcam_overlay"], second["gradcam_overlay"])
        entries = first["top3_predictions"]
        self.assertEqual({entry["class"] for entry in entries}, set(self.names))
        probs = [entry["prob"] for entry in entries]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertAlmostEqual(sum(probs), 1.0, places=6)
        self.assertTrue(all(np.isfinite(prob) and 0 <= prob <= 1 for prob in probs))
        self.assertEqual(first["confidence"], probs[0])
        self.assertEqual(first["predicted_class"], entries[0]["class"])
        self.assertEqual(first["gradcam_overlay"].mode, "RGB")
        self.assertEqual(first["gradcam_overlay"].size, image.size)
        self.assertTrue(all(parameter.device.type == "cpu" for parameter in predictor.model.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in predictor.model.parameters()))
        self.assertFalse(predictor.model.training)
        self.assertEqual(hook_count(predictor.model), initial)
        np.testing.assert_array_equal(image, before)

    def test_no_download_and_training_preprocessing(self):
        with patch("torch.hub.download_url_to_file", side_effect=AssertionError("Network forbidden")):
            predictor = LeafPredictor(*self.paths)
        image = Image.new("RGB", (10, 20), (255, 0, 0))
        tensor = predictor._transform(image)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        expected = (torch.tensor([1.0, 0.0, 0.0]) - torch.tensor(MEAN)) / torch.tensor(STD)
        torch.testing.assert_close(tensor[:, 0, 0], expected)
        self.assertTrue(all(not module.inplace for module in predictor.model.modules()
                            if isinstance(module, (nn.ReLU, nn.Hardswish, nn.Hardsigmoid))))
        final_conv = [module for module in predictor.model.modules() if isinstance(module, nn.Conv2d)][-1]
        self.assertIs(predictor._target, final_conv)

    def test_fewer_than_three_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            names = self.names[:2]
            paths = write_fixture(Path(directory), checkpoint_fixture(names), names)
            result = LeafPredictor(*paths).predict(synthetic_leaf()[0], overlay_alpha=0)
        self.assertEqual(len(result["top3_predictions"]), 2)
        np.testing.assert_array_equal(result["gradcam_overlay"], synthetic_leaf()[0])

    def test_missing_and_mismatched_artifacts(self):
        with self.assertRaises(FileNotFoundError):
            LeafPredictor(self.folder / "absent.pt", self.paths[1])
        with self.assertRaises(FileNotFoundError):
            LeafPredictor(self.paths[0], self.folder / "absent.json")
        mutations = [
            {"arch": "unsupported"}, {"image_size": 256}, {"mean": [0, 0, 0]},
            {"std": [0, 0, 0]}, {"class_names": list(reversed(self.names))},
            {"model_state_dict": {}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            for mutation in mutations:
                with self.subTest(fields=list(mutation)):
                    checkpoint = dict(self.checkpoint)
                    checkpoint.update(mutation)
                    paths = write_fixture(Path(directory), checkpoint, self.names)
                    with self.assertRaises(ValueError):
                        LeafPredictor(*paths)
            checkpoint = dict(self.checkpoint)
            del checkpoint["mean"]
            paths = write_fixture(Path(directory), checkpoint, self.names)
            with self.assertRaisesRegex(ValueError, "missing fields"):
                LeafPredictor(*paths)
            paths = write_fixture(Path(directory), self.checkpoint, ["duplicate"] * 3)
            with self.assertRaisesRegex(ValueError, "unique class names"):
                LeafPredictor(*paths)

    def test_invalid_prediction_inputs(self):
        for invalid in (None, Image.new("L", (10, 10))):
            with self.assertRaises(TypeError):
                self.predictor.predict(invalid)
        for alpha in (-0.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                self.predictor.predict(synthetic_leaf()[0], overlay_alpha=alpha)


if __name__ == "__main__":
    unittest.main()
