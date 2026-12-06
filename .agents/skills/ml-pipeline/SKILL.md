---
name: ml-pipeline
description: Enforces leak-free PyTorch training, OpenCV lesion severity estimation, Grad-CAM explainability, and IEEE-ready evaluation plots for PlantVillage leaf disease classification.
---

# Plant Disease ML & CV Pipeline Rules

## 1. Data Split & Preprocessing
- Use a fixed random seed (`42`) and stratified split: 70% train, 15% validation, 15% test.
- Apply data augmentation (random flips, rotations, color jitter) ONLY to the training loader—never to validation or test sets.
- Resize images to `224x224` and normalize with ImageNet mean/std.

## 2. Model & Training (Colab Free T4 GPU Friendly)
- Default to a lightweight backbone (MobileNetV3-Small or custom 3-block CNN / ResNet18) so training finishes within 15–25 minutes on a free Colab GPU and runs fast on CPU at inference.
- Save the best checkpoint by validation macro F1-score to `models/best_model.pt` alongside `models/class_names.json`.

## 3. OpenCV Severity Estimation & Grad-CAM
- Severity module (`src/severity.py`): Segment total leaf area vs. diseased lesion area using HSV color thresholding + Otsu segmentation, returning `severity_percent` (0–100%) and a binary lesion overlay image.
- Explainability module (`src/gradcam.py`): Hook the final convolutional layer, generate a normalized Grad-CAM heatmap, and blend it cleanly over the original RGB leaf image.

## 4. IEEE Report Artifacts (Auto-Generated)
- On the untouched test set, compute and save to `reports/metrics.json`: overall accuracy, macro precision, macro recall, macro F1-score, and per-class scores.
- Export high-DPI (`300 dpi`) figures to `reports/`: `training_curves.png`, `confusion_matrix.png`, and `sample_gradcam_grid.png`.

