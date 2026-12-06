"""Train and evaluate MobileNetV3-Small on an ImageFolder dataset.

Examples (run from the project root):
    python notebooks/train.py --data-dir data/plantvillage
    python notebooks/train.py --smoke-test
    python notebooks/train.py --smoke-test --smoke-weights pretrained

Normal runs require cached ImageNet weights or internet access. Smoke tests use
random weights by default, force CPU, and remove their synthetic data AND outputs
on exit. Synthetic scores validate plumbing only, not disease-detection quality.
Existing output artifacts are never overwritten by a new run. Colab GPU use
requires CUDA-enabled PyTorch; the project's CPU wheels cannot use a GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

SEED = 42
IMAGE_SIZE = 224
ARCH = "mobilenet_v3_small"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
MODEL_FILES = ("best_model.pt", "class_names.json")
REPORT_FILES = (
    "metrics.json",
    "training_curves.png",
    "confusion_matrix.png",
    "sample_gradcam_grid.png",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument(
        "--smoke-weights", choices=("random", "pretrained"), default="random",
        help="Smoke-test weights only; random needs no download (default).",
    )
    args = parser.parse_args()
    if not args.smoke_test and args.data_dir is None:
        parser.error("--data-dir is required unless --smoke-test is used")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 2:
        parser.error("--batch-size must be at least 2 for BatchNorm training")
    return args


def seed_everything() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def discover_and_split(data_dir: Path):
    if not data_dir.is_dir():
        raise ValueError(f"Dataset directory does not exist: {data_dir}")
    try:
        dataset = datasets.ImageFolder(str(data_dir))
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"Expected nonempty class folders in {data_dir}: {exc}") from exc
    if len(dataset.classes) < 2:
        raise ValueError("Classification requires at least two nonempty classes")
    targets = np.asarray(dataset.targets)
    indices = np.arange(len(dataset))
    try:
        train, holdout = train_test_split(
            indices, test_size=0.30, stratify=targets, random_state=SEED,
        )
        val, test = train_test_split(
            holdout, test_size=0.50, stratify=targets[holdout], random_state=SEED,
        )
    except ValueError as exc:
        raise ValueError(
            "Not enough images per class for stratified 70/15/15 splitting. "
            "Add images to underrepresented classes. " + str(exc)
        ) from exc
    splits = {"train": train, "val": val, "test": test}
    groups = [set(part.tolist()) for part in splits.values()]
    assert len(set.union(*groups)) == len(dataset)
    assert sum(map(len, groups)) == len(dataset)
    expected_classes = set(range(len(dataset.classes)))
    for name, part in splits.items():
        if set(targets[part].tolist()) != expected_classes:
            raise ValueError(f"{name} lacks a class; add images before splitting")
    if len(train) < 2:
        raise ValueError("Training requires at least two samples")

    # Byte-identical files must not leak across splits, including renamed copies.
    seen = {}
    for split, part in splits.items():
        for index in part:
            path, label = dataset.samples[int(index)]
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    image.convert("RGB").load()
                hasher = hashlib.sha256()
                with open(path, "rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        hasher.update(chunk)
                digest = hasher.hexdigest()
            except (OSError, ValueError, SyntaxError) as exc:
                raise ValueError(f"Unreadable image: {path}: {exc}") from exc
            previous = seen.get(digest)
            if previous and (previous[0] != split or previous[1] != label):
                raise ValueError(
                    f"Duplicate image crosses splits or labels: {previous[2]} / "
                    f"{path}. Deduplicate the source dataset before training."
                )
            seen[digest] = (split, label, path)
    return dataset, splits


def build_loaders(data_dir, dataset, splits, batch_size, device):
    common = [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        *common,
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), *common,
    ])
    loaders = {}
    subsets = {}
    for name, indices in splits.items():
        copy = datasets.ImageFolder(
            str(data_dir), transform=train_transform if name == "train" else eval_transform,
        )
        assert copy.class_to_idx == dataset.class_to_idx
        assert copy.samples == dataset.samples
        subsets[name] = Subset(copy, indices.tolist())
        # Only drop a final singleton, which would break the classifier BatchNorm.
        drop_last = name == "train" and len(indices) % batch_size == 1
        loaders[name] = DataLoader(
            subsets[name], batch_size=batch_size, shuffle=name == "train",
            num_workers=0, pin_memory=device.type == "cuda", drop_last=drop_last,
            generator=torch.Generator().manual_seed(SEED),
        )
    return loaders, subsets


def build_model(num_classes: int, pretrained: bool) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    try:
        model = models.mobilenet_v3_small(weights=weights)
    except Exception as exc:
        if not pretrained:
            raise
        raise RuntimeError(
            "Could not load ImageNet weights. Check internet access or the torch "
            "cache; offline smoke tests can use --smoke-weights random."
        ) from exc
    model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    # Preserve the target convolution's output for its activation/gradient hooks.
    for module in model.modules():
        if isinstance(module, (nn.ReLU, nn.Hardswish, nn.Hardsigmoid)):
            module.inplace = False
    return model


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    total = 0
    truth, predictions = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        if not torch.isfinite(loss):
            raise RuntimeError("Training loss is not finite")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
        truth.extend(labels.detach().cpu().tolist())
        predictions.extend(logits.detach().argmax(1).cpu().tolist())
    return total_loss / total, accuracy_score(truth, predictions)


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    total_loss = 0.0
    truth, predictions = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, labels, reduction="sum")
        if not torch.isfinite(loss):
            raise RuntimeError("Evaluation loss is not finite")
        total_loss += loss.item()
        truth.extend(labels.cpu().tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
    return {
        "loss": total_loss / len(truth),
        "accuracy": float(accuracy_score(truth, predictions)),
        "macro_f1": float(f1_score(
            truth, predictions, labels=list(range(num_classes)),
            average="macro", zero_division=0,
        )),
        "truth": truth,
        "predictions": predictions,
    }


def save_checkpoint(model, class_names, destination, epoch, val_f1):
    torch.save({
        "model_state_dict": {
            key: value.detach().cpu().clone() for key, value in model.state_dict().items()
        },
        "class_names": class_names,
        "arch": ARCH,
        "image_size": IMAGE_SIZE,
        "mean": list(MEAN),
        "std": list(STD),
        "seed": SEED,
        "epoch": epoch,
        "validation_macro_f1": val_f1,
    }, destination)


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def prepare_outputs(output_dir, reports_dir):
    for directory, names in ((output_dir, MODEL_FILES), (reports_dir, REPORT_FILES)):
        for name in names:
            destination = directory / name
            if destination.exists():
                raise FileExistsError(
                    f"Refusing to overwrite {destination}; choose a fresh output directory"
                )
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)


def save_training_curves(history, path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    epochs = [row["epoch"] for row in history]
    for axis, metric in zip(axes[:2], ("loss", "accuracy")):
        for split in ("train", "val"):
            axis.plot(epochs, [row[f"{split}_{metric}"] for row in history], label=split)
        axis.set_title(metric.title())
        axis.legend()
    axes[2].plot(epochs, [row["val_macro_f1"] for row in history], label="validation")
    axes[2].set_title("Validation macro F1")
    axes[2].legend()
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_confusion_matrix(truth, predictions, class_names, path):
    count = len(class_names)
    matrix = confusion_matrix(truth, predictions, labels=list(range(count)))
    side = max(6, count * 0.38)
    fig, axis = plt.subplots(figsize=(side + 2, side))
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis, label="Images")
    axis.set_xticks(range(count), labels=class_names, rotation=90, fontsize=7)
    axis.set_yticks(range(count), labels=class_names, fontsize=7)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Held-out test confusion matrix")
    if count <= 15:
        for row in range(count):
            for col in range(count):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center",
                          color="white" if matrix[row, col] > matrix.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def save_gradcam_grid(model, test_subset, class_names, device, path):
    model.eval()
    target = next(module for module in reversed(list(model.modules()))
                  if isinstance(module, nn.Conv2d))
    captured = {}
    gradient_handles = []

    def capture_gradient(gradient):
        captured["gradient"] = gradient.detach().clone()

    def capture_activation(_module, _inputs, output):
        captured["activation"] = output.detach().clone()
        gradient_handles.append(output.register_hook(capture_gradient))

    handle = target.register_forward_hook(capture_activation)
    count = min(6, len(test_subset))
    fig, axes = plt.subplots(count, 2, figsize=(8, 3 * count), squeeze=False)
    try:
        for index in range(count):
            tensor, label = test_subset[index]
            captured.clear()
            with torch.enable_grad():
                model.zero_grad(set_to_none=True)
                logits = model(tensor.unsqueeze(0).to(device))
                predicted = int(logits.argmax(1).item())
                logits[0, predicted].backward()
            weights = captured["gradient"].mean(dim=(2, 3), keepdim=True)
            cam = (weights * captured["activation"]).sum(dim=1, keepdim=True).relu()
            cam = F.interpolate(cam, (IMAGE_SIZE, IMAGE_SIZE), mode="bilinear",
                                align_corners=False)[0, 0].cpu().numpy()
            cam -= cam.min()
            cam /= max(float(cam.max()), 1e-8)
            rgb = tensor.permute(1, 2, 0).numpy() * np.asarray(STD) + np.asarray(MEAN)
            rgb = np.clip(rgb, 0, 1)
            axes[index, 0].imshow(rgb)
            axes[index, 0].set_title(f"True: {class_names[label]}", fontsize=9)
            axes[index, 1].imshow(rgb)
            axes[index, 1].imshow(cam, cmap="jet", alpha=0.4, vmin=0, vmax=1)
            axes[index, 1].set_title(f"Grad-CAM: {class_names[predicted]}", fontsize=9)
            for axis in axes[index]:
                axis.axis("off")
            for gradient_handle in gradient_handles:
                gradient_handle.remove()
            gradient_handles.clear()
        fig.tight_layout()
        fig.savefig(path, dpi=300)
    finally:
        handle.remove()
        for gradient_handle in gradient_handles:
            gradient_handle.remove()
        model.zero_grad(set_to_none=True)
        plt.close(fig)


def evaluate_test_and_plot(model, loaders, subsets, class_names, splits,
                           history, device, output_dir, reports_dir, smoke_test):
    checkpoint = torch.load(output_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    test = evaluate(model, loaders["test"], device, len(class_names))
    labels = list(range(len(class_names)))
    precision, recall, f1, support = precision_recall_fscore_support(
        test["truth"], test["predictions"], labels=labels, zero_division=0,
    )
    metrics = {
        "dataset_kind": "synthetic_smoke_test" if smoke_test else "real_dataset",
        "evaluation_split": "test",
        "seed": SEED,
        "arch": ARCH,
        "image_size": IMAGE_SIZE,
        "class_names": class_names,
        "split_counts": {name: len(indices) for name, indices in splits.items()},
        "best_epoch": checkpoint["epoch"],
        "accuracy": test["accuracy"],
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "test_loss": test["loss"],
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(class_names)
        },
    }
    write_json(reports_dir / "metrics.json", metrics)
    save_training_curves(history, reports_dir / "training_curves.png")
    save_confusion_matrix(test["truth"], test["predictions"], class_names,
                          reports_dir / "confusion_matrix.png")
    save_gradcam_grid(model, subsets["test"], class_names, device,
                      reports_dir / "sample_gradcam_grid.png")
    print(f"Held-out test macro F1: {metrics['macro_f1']:.4f}", flush=True)
    return metrics


def run_training(data_dir, epochs, batch_size, output_dir, reports_dir,
                 smoke_test=False, pretrained=True):
    seed_everything()
    device = torch.device("cuda" if not smoke_test and torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    dataset, splits = discover_and_split(data_dir)
    loaders, subsets = build_loaders(data_dir, dataset, splits, batch_size, device)
    prepare_outputs(output_dir, reports_dir)
    model = build_model(len(dataset.classes), pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    write_json(output_dir / "class_names.json", dataset.classes)
    print(f"Device: {device}; split sizes: "
          f"{ {name: len(part) for name, part in splits.items()} }", flush=True)
    history = []
    best_f1 = -1.0
    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_one_epoch(model, loaders["train"], optimizer, device)
        val = evaluate(model, loaders["val"], device, len(dataset.classes))
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
            "val_loss": val["loss"], "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
        })
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            save_checkpoint(model, dataset.classes, output_dir / "best_model.pt", epoch, best_f1)
        print(f"Epoch {epoch}/{epochs}: train loss={train_loss:.4f}, "
              f"validation macro F1={val['macro_f1']:.4f}", flush=True)
    return evaluate_test_and_plot(
        model, loaders, subsets, dataset.classes, splits, history, device,
        output_dir, reports_dir, smoke_test,
    )


def verify_smoke_outputs(output_dir, reports_dir):
    for directory, names in ((output_dir, MODEL_FILES), (reports_dir, REPORT_FILES)):
        for name in names:
            path = directory / name
            assert path.is_file() and path.stat().st_size > 0, f"Missing artifact: {path}"
    checkpoint = torch.load(output_dir / "best_model.pt", map_location="cpu", weights_only=True)
    names = json.loads((output_dir / "class_names.json").read_text(encoding="utf-8"))
    assert checkpoint["class_names"] == names and len(names) == 3
    assert checkpoint["arch"] == ARCH and checkpoint["image_size"] == IMAGE_SIZE
    assert checkpoint["epoch"] == 1
    model = build_model(3, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert output.shape == (1, 3) and torch.isfinite(output).all()
    metrics = json.loads((reports_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["dataset_kind"] == "synthetic_smoke_test"
    assert metrics["evaluation_split"] == "test"
    assert metrics["split_counts"] == {"train": 42, "val": 9, "test": 9}
    assert set(metrics["per_class"]) == set(names)
    assert sum(row["support"] for row in metrics["per_class"].values()) == 9
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
        assert np.isfinite(metrics[key]) and 0 <= metrics[key] <= 1
    assert np.isfinite(metrics["test_loss"])
    for row in metrics["per_class"].values():
        for key in ("precision", "recall", "f1"):
            assert np.isfinite(row[key]) and 0 <= row[key] <= 1
    for name in REPORT_FILES:
        if name.endswith(".png"):
            with Image.open(reports_dir / name) as image:
                assert image.format == "PNG"
                assert all(abs(value - 300) < 1 for value in image.info["dpi"])
                image.load()


def run_smoke_test(args):
    print("SMOKE TEST: synthetic scores are not real disease-detection metrics. "
          "Using temporary data and outputs; --data-dir, --epochs, --output-dir "
          "and --reports-dir are ignored.", flush=True)
    with tempfile.TemporaryDirectory(prefix="plantvillage-smoke-") as directory:
        root = Path(directory)
        rng = np.random.default_rng(SEED)
        for label in range(3):
            folder = root / "data" / f"class_{label}"
            folder.mkdir(parents=True)
            for index in range(20):
                image = rng.integers(0, 80, size=(64, 64, 3), dtype=np.uint8)
                image[:, :, label] += 150
                Image.fromarray(image).save(folder / f"image_{index:02d}.png")
        run_training(
            root / "data", 1, args.batch_size, root / "models", root / "reports",
            smoke_test=True, pretrained=args.smoke_weights == "pretrained",
        )
        verify_smoke_outputs(root / "models", root / "reports")
    assert not root.exists(), "Temporary smoke-test artifacts were not cleaned up"
    print("Smoke test passed: checkpoint, metrics, and 300-dpi plots verified; "
          "temporary data and outputs removed.", flush=True)


def main():
    args = parse_args()
    try:
        if args.smoke_test:
            run_smoke_test(args)
        else:
            run_training(args.data_dir, args.epochs, args.batch_size,
                         args.output_dir, args.reports_dir)
    except (ValueError, OSError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc


if __name__ == "__main__":
    main()
