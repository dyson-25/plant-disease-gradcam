# Project: Plant Leaf Disease Detection, Severity Estimation & Grad-CAM

## Stack & Environment
- Python: 3.10+ inside `.venv/` (never install packages globally)
- ML / CV: PyTorch, torchvision, OpenCV (`opencv-python-headless`), NumPy, scikit-learn, matplotlib
- Demo Web App: Streamlit (primary free-host UI) in `app/main.py`
- Dataset: PlantVillage (stored locally in `data/plantvillage/` or mounted in Google Colab; NEVER commit `data/`)

## Folder Map
- `notebooks/` — Google Colab GPU training & evaluation scripts
- `src/` — Reusable inference, OpenCV severity mask, and Grad-CAM modules
- `app/` — Live diagnostic web application
- `models/` — Exported `best_model.pt` and `class_names.json`
- `reports/` — Saved confusion matrix, ROC curves, and metrics JSON for the IEEE report

## Non-Negotiable Rules
1. Never fabricate, estimate, or hardcode accuracy, precision, recall, F1, or ROC-AUC numbers—always compute and save them from the real held-out test set.
2. Always keep training/validation/test splits strictly separated before any augmentation to prevent data leakage.
3. Never install new Python packages without asking first and updating `requirements.txt`.
4. Before editing more than 1 file, output a short read-only plan and wait for approval.
5. Keep inference CPU-compatible so the deployed app runs on free Hugging Face Spaces / Streamlit Community Cloud tiers.

