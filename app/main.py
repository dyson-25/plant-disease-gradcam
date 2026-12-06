"""Botanical diagnostic demo backed by the project's CPU inference modules.

Run from the project root when ready:
    .venv/bin/python -m streamlit run app/main.py

Place the matching best_model.pt/class_names.json artifacts in models/ and real
sample JPG/PNG images in app/samples/. Neither models nor samples are generated
or downloaded by this app. Confidence is not calibrated diagnostic certainty;
color-based severity and Grad-CAM are explanatory aids, not validated diagnoses.
"""

from __future__ import annotations

import hashlib
import html
import io
import logging
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gradcam import LeafPredictor
from src.severity import estimate_severity

MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"
CLASS_NAMES_PATH = PROJECT_ROOT / "models" / "class_names.json"
SAMPLES_DIR = PROJECT_ROOT / "app" / "samples"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 4_000_000
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}
LOGGER = logging.getLogger(__name__)

CSS = """
<style>
:root { color-scheme: light; }
.stApp, [data-testid="stAppViewContainer"] {
    background: #F7F9F7; color: #334155;
}
[data-testid="stHeader"] { background: #F7F9F7; }
.block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 3rem; }
h1, h2, h3 { color: #1B4332; letter-spacing: -0.025em; }
h1 { font-size: 2.1rem !important; }
[data-testid="stVerticalBlockBorderWrapper"] > div {
    background: #FFFFFF; border-radius: 12px;
}
[data-testid="stFileUploaderDropzone"] {
    background: #FFFFFF; border: 1px dashed #94A99B; border-radius: 10px;
    color: #334155;
}
[data-testid="stFileUploaderDropzone"] svg { color: #1B4332; }
[data-baseweb="select"] > div { background: #FFFFFF; color: #334155; }
button[kind="primary"] { background: #1B4332; border-color: #1B4332; color: #FFFFFF; }
button:focus-visible, [role="combobox"]:focus-visible {
    outline: 2px solid #1B4332; outline-offset: 3px;
}
.lab-kicker { color: #52695B; font-size: .75rem; letter-spacing: .12em;
    text-transform: uppercase; margin-bottom: .4rem; }
.lab-note { color: #526173; line-height: 1.55; }
.lab-status, .severity-badge { display: inline-block; padding: .3rem .7rem;
    border-radius: 999px; font-size: .8rem; font-weight: 600; }
.lab-status { background: #E9EEEB; color: #334155; margin-top: .5rem; }
.lab-status.ready, .severity-low { background: #E7F0E9; color: #1B4332; }
.severity-moderate { background: #FFF3D6; color: #805800; }
.severity-high { background: #FBE9EC; color: #A3273D; }
.metric-card { background: #FFFFFF; border: 1px solid #DCE5DE; border-radius: 12px;
    padding: 1.2rem; min-height: 140px; margin-bottom: 1rem; }
.metric-label { color: #526173; font-size: .85rem; margin-bottom: .6rem; }
.metric-value { color: #1B4332; font-size: 1.6rem; font-weight: 600;
    line-height: 1.3; overflow-wrap: anywhere; }
.metric-detail { margin-top: .6rem; }
.setup-notice { background: #FFFFFF; border: 1px solid #DCE5DE;
    border-left: 4px solid #1B4332; border-radius: 8px; padding: 1rem 1.2rem;
    color: #334155; margin: 1rem 0; }
</style>
"""


def format_class_name(name: str) -> str:
    parts = [" ".join(part.replace("_", " ").split()) for part in name.split("___")]
    return " — ".join(part[:1].upper() + part[1:] for part in parts if part)


def artifact_signature(path: Path) -> tuple[str, int, int]:
    stat = path.stat()
    if not path.is_file():
        raise FileNotFoundError(f"Not a file: {path.name}")
    return str(path), stat.st_mtime_ns, stat.st_size


@st.cache_resource(show_spinner=False, max_entries=1)
def load_predictor(
    model_signature: tuple[str, int, int],
    names_signature: tuple[str, int, int],
) -> LeafPredictor:
    """One CPU model per artifact version; file metadata invalidates the cache."""
    return LeafPredictor(model_signature[0], names_signature[0])


def discover_samples() -> tuple[list[str], str | None]:
    if not SAMPLES_DIR.exists():
        return [], None
    try:
        samples = sorted(
            (path.name for path in SAMPLES_DIR.iterdir()
             if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES),
            key=str.casefold,
        )
        return samples, None
    except OSError:
        LOGGER.exception("Unable to list sample images")
        return [], "Sample images could not be read. Check permissions on app/samples/."


def choose_source(source: str) -> None:
    st.session_state["active_source"] = source
    st.session_state.pop("analysis", None)


def read_active_image(samples: list[str]) -> tuple[bytes | None, str]:
    source = st.session_state.get("active_source")
    if source == "sample":
        name = st.session_state.get("sample_choice", "")
        if not name:
            return None, ""
        if name not in samples:
            raise ValueError("That sample is no longer available; select another image")
        path = SAMPLES_DIR / name
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError("The sample exceeds the 10 MB image limit")
        with path.open("rb") as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
        return data, name
    if source == "upload":
        upload = st.session_state.get("leaf_upload")
        if upload is not None:
            if upload.size > MAX_FILE_BYTES:
                raise ValueError("Please upload an image smaller than 10 MB")
            return upload.getvalue(), upload.name
    return None, ""


def decode_image(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_FILE_BYTES:
        raise ValueError("Please choose a nonempty image no larger than 10 MB")
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in {"JPEG", "PNG"}:
                raise ValueError("Only genuine JPEG and PNG images are supported")
            width, height = source.size
            if min(width, height) < 3 or width * height > MAX_PIXELS:
                raise ValueError("Use an image at least 3×3 pixels and no larger than 4 megapixels")
            if getattr(source, "n_frames", 1) != 1:
                raise ValueError("Please use a still image rather than an animated PNG")
            source.load()
            oriented = ImageOps.exif_transpose(source)
            if "A" in oriented.getbands() or "transparency" in oriented.info:
                rgba = oriented.convert("RGBA")
                background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                return Image.alpha_composite(background, rgba).convert("RGB")
            return oriented.convert("RGB")


def metric_card(label: str, value: str, badge: str | None = None) -> None:
    detail = ""
    if badge in {"Low", "Moderate", "High"}:
        detail = (f'<div class="metric-detail"><span class="severity-badge severity-{badge.lower()}">'
                  f'{badge}</span></div>')
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{html.escape(label)}</div>'
        f'<div class="metric-value">{html.escape(value)}</div>{detail}</div>',
        unsafe_allow_html=True,
    )


def render_probabilities(entries: list[dict]) -> None:
    fig, axis = plt.subplots(figsize=(9, 2.6), layout="constrained")
    try:
        labels = [format_class_name(entry["class"]) for entry in entries]
        values = [100 * entry["prob"] for entry in entries]
        positions = list(range(len(entries)))
        axis.barh(positions, values, color="#1B4332", height=0.5)
        axis.set_yticks(positions, labels=labels)
        axis.invert_yaxis()
        axis.set_xlim(0, 100)
        axis.set_xlabel("Class probability (%)", color="#334155")
        axis.tick_params(colors="#334155", length=0)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#E7EDE8")
        for spine in axis.spines.values():
            spine.set_visible(False)
        for position, value in zip(positions, values):
            axis.text(min(value + 1.5, 99), position, f"{value:.1f}%", va="center",
                      ha="right" if value > 90 else "left", color="#334155", fontsize=10,
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        st.pyplot(fig, width="stretch")
    finally:
        plt.close(fig)


def render_results(image: Image.Image, severity: dict, prediction: dict) -> None:
    st.subheader("Diagnostic results")
    columns = st.columns(3)
    with columns[0]:
        metric_card("Predicted disease", format_class_name(prediction["predicted_class"]))
    with columns[1]:
        metric_card("Confidence", f"{prediction['confidence'] * 100:.1f}%")
    with columns[2]:
        metric_card("Estimated severity", f"{severity['severity_percent']:.2f}%",
                    severity["severity_level"])
    st.caption("Severity bands use the unrounded value: Low <15% · Moderate 15–40% · High >40%.")
    proof = [
        ("Original Leaf", image, "The RGB image used for this analysis."),
        ("Grad-CAM Attention Heatmap", prediction["gradcam_overlay"],
         "Model attention for the predicted class—not lesion segmentation."),
        ("OpenCV Lesion Mask", severity["lesion_overlay"],
         "Colored overlay highlights pixels counted as lesions; this is not a raw binary mask."),
    ]
    for column, (title, visual, caption) in zip(st.columns(3), proof):
        with column, st.container(border=True):
            st.markdown(f"**{title}**")
            st.image(visual, width="stretch")
            st.caption(caption)
    with st.container(border=True):
        st.markdown("#### Top-3 class probabilities")
        render_probabilities(prediction["top3_predictions"])
    st.caption(
        "Confidence is an uncalibrated model probability. Severity is a color-based area estimate "
        "that can be affected by lighting and background. These outputs are not a validated diagnosis."
    )


def main() -> None:
    st.set_page_config(page_title="Plant Leaf Diagnostics", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(CSS, unsafe_allow_html=True)
    samples, sample_error = discover_samples()
    predictor = None
    version = None
    setup_message = None
    try:
        version = (artifact_signature(MODEL_PATH), artifact_signature(CLASS_NAMES_PATH))
        with st.spinner("Preparing CPU model…"):
            predictor = load_predictor(*version)
    except FileNotFoundError:
        setup_message = (
            "The trained model is not available yet. Add the matching best_model.pt and "
            "class_names.json from Colab to the project's models/ folder, then refresh this page. "
            "You can still upload and preview a leaf image below."
        )
    except Exception:
        LOGGER.exception("Unable to load CPU checkpoint")
        setup_message = (
            "The model could not be loaded. Check that best_model.pt and class_names.json are a "
            "matching export from notebooks/train.py and are readable. Replace incompatible or "
            "damaged artifacts and refresh. No prediction will be shown until loading succeeds."
        )

    heading, status, sample_column = st.columns([5, 2, 3], vertical_alignment="center")
    with heading:
        st.markdown('<div class="lab-kicker">Botanical laboratory</div>', unsafe_allow_html=True)
        st.title("Plant Leaf Diagnostics")
        st.caption("Disease classification · Visible lesion severity · Model attention")
    with status:
        ready = predictor is not None
        st.markdown(
            f'<span class="lab-status{" ready" if ready else ""}" role="status">'
            f'{"CPU Ready" if ready else "Model setup required"}</span>', unsafe_allow_html=True,
        )
    with sample_column:
        if st.session_state.get("sample_choice", "") not in ["", *samples]:
            st.session_state["sample_choice"] = ""
            if st.session_state.get("active_source") == "sample":
                choose_source("none")
        st.selectbox(
            "Load Sample Leaf", options=["", *samples], key="sample_choice",
            format_func=lambda value: value if value else "Choose a sample…",
            disabled=not samples, on_change=choose_source, args=("sample",),
        )
        if not samples:
            st.caption("No samples yet. Add JPG/PNG test leaves to app/samples/ after Colab finishes.")
        elif len(samples) < 3:
            st.caption("Add at least three real test leaves for the review demonstration.")
        if sample_error:
            st.caption(sample_error)
    if setup_message:
        st.markdown(f'<div class="setup-notice">{html.escape(setup_message)}</div>', unsafe_allow_html=True)
        st.session_state.pop("analysis", None)

    with st.container(border=True):
        st.subheader("Leaf image")
        st.caption("Use one prominent leaf on a contrasting background. JPEG/PNG · up to 10 MB and 4 megapixels.")
        st.file_uploader(
            "Upload a leaf image", type=["jpg", "jpeg", "png"], key="leaf_upload",
            on_change=choose_source, args=("upload",),
            help="Drag and drop an image here. The latest upload or sample selection becomes active.",
        )
        try:
            data, name = read_active_image(samples)
            if data is None:
                st.caption("Upload an image or choose a sample to begin.")
                return
            image = decode_image(data)
        except (ValueError, OSError, UnidentifiedImageError,
                Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            st.session_state.pop("analysis", None)
            st.warning(f"Unable to use this image. {exc}")
            return
        st.text(f"Active image: {name}")
        st.image(image, caption="Input preview", width=min(440, image.width))

    image_key = hashlib.sha256(data).hexdigest()
    key = (image_key, version)
    analysis = st.session_state.get("analysis")
    if (not analysis or analysis["key"] != key
            or (predictor is not None and "prediction" not in analysis and "error" not in analysis)):
        analysis = {"key": key}
        try:
            with st.spinner("Checking visible leaf and lesion pixels…"):
                analysis["severity"] = estimate_severity(image)
        except ValueError as exc:
            analysis["error"] = (
                f"Leaf segmentation could not be completed: {exc}. "
                "Try a clear, evenly lit image of one leaf on a contrasting background."
            )
        except Exception:
            LOGGER.exception("Unexpected severity processing error")
            analysis["error"] = "This image could not be processed. Please try another leaf photograph."
        if "error" not in analysis and predictor is not None:
            try:
                with st.spinner("Classifying on CPU and generating Grad-CAM…"):
                    analysis["prediction"] = predictor.predict(image)
            except Exception:
                LOGGER.exception("CPU inference failed")
                analysis["error"] = (
                    "The model could not analyze this image. Try another photograph or check the model artifacts."
                )
        st.session_state["analysis"] = analysis
    if "error" in analysis:
        st.warning(analysis["error"])
        return
    if predictor is None:
        st.caption("Image is ready. Diagnostic results will appear once the trained model is available.")
        return
    render_results(image, analysis["severity"], analysis["prediction"])


if __name__ == "__main__":
    main()
