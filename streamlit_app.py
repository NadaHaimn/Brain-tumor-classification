from pathlib import Path
import os

import numpy as np
import streamlit as st
from PIL import Image


IMAGE_SIZE = 150
CLASS_NAMES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor",
]
CLASS_LABELS = {
    "glioma_tumor": "Glioma",
    "meningioma_tumor": "Meningioma",
    "no_tumor": "No tumor detected",
    "pituitary_tumor": "Pituitary tumor",
}
MODEL_PATH = Path(
    os.environ.get("BRAIN_TUMOR_MODEL", "model/brain_tumor_model.keras")
)


st.set_page_config(
    page_title="NeuroScan | MRI Classifier",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(35, 83, 106, .20), transparent 38%),
            #0b1118;
        color: #e7edf4;
    }
    [data-testid="stSidebar"] {
        background: #101923;
        border-right: 1px solid #253342;
    }
    .block-container { max-width: 1180px; padding-top: 2.5rem; }
    .eyebrow {
        color: #6bd8c3; font-size: .76rem; font-weight: 700;
        letter-spacing: .16em; text-transform: uppercase;
    }
    .hero-title { font-size: clamp(2.4rem, 5vw, 4.2rem); line-height: 1.05; margin: .4rem 0; }
    .subtle { color: #9aabba; font-size: 1.05rem; }
    .panel {
        border: 1px solid #273746; border-radius: 18px; padding: 1.4rem;
        background: rgba(17, 27, 38, .82);
    }
    .result-label { color: #9aabba; font-size: .9rem; }
    .result-value { color: #6bd8c3; font-size: 1.8rem; font-weight: 700; }
    div[data-testid="stFileUploader"] {
        border: 1px dashed #496176; border-radius: 16px; padding: .5rem;
        background: rgba(18, 30, 42, .65);
    }
    div.stButton > button[kind="primary"] {
        background: #60d3bd; border: 0; color: #071510; font-weight: 700;
        border-radius: 10px; min-height: 2.8rem;
    }
    div.stButton > button[kind="primary"]:hover { background: #8be5d3; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    from tensorflow.keras.models import load_model as keras_load_model

    return keras_load_model(model_path)


def prepare_image(image: Image.Image) -> np.ndarray:
    """Match the notebook's 150x150 OpenCV BGR, unnormalized model input."""
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
    rgb_array = np.asarray(resized, dtype=np.float32)
    bgr_array = rgb_array[..., ::-1].copy()
    return np.expand_dims(bgr_array, axis=0)


def readable_label(class_name: str) -> str:
    return CLASS_LABELS.get(class_name, class_name.replace("_", " ").title())


with st.sidebar:
    st.markdown("## 🧠 NeuroScan")
    st.caption("Brain MRI image classification")
    st.divider()
    st.markdown("### Model status")
    if MODEL_PATH.is_file():
        st.success(f"Model found: `{MODEL_PATH}`")
    else:
        st.warning("No trained model found")
        st.caption(
            "Place your trained Keras model at "
            "`model/brain_tumor_model.keras`, or set "
            "`BRAIN_TUMOR_MODEL` to its path."
        )
    st.divider()
    st.markdown("### Supported classes")
    for label in CLASS_LABELS.values():
        st.markdown(f"- {label}")

st.markdown('<p class="eyebrow">MRI screening workspace</p>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">A clearer look at<br>brain MRI scans.</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtle">Upload an MRI image to get a model-generated classification '
    "and confidence breakdown.</p>",
    unsafe_allow_html=True,
)
st.write("")

upload_col, info_col = st.columns([1.15, 0.85], gap="large")
with upload_col:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### Upload scan")
    uploaded_file = st.file_uploader(
        "Choose a brain MRI image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG and PNG.",
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded MRI scan", use_container_width=True)
        predict_clicked = st.button(
            "Analyze image", type="primary", use_container_width=True
        )
    else:
        image = None
        predict_clicked = False
        st.info("Add an MRI image to prepare an analysis.")
    st.markdown("</div>", unsafe_allow_html=True)

with info_col:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown("### About this demo")
    st.markdown(
        "This interface uses a trained Keras image-classification model to "
        "score four categories: glioma, meningioma, no tumor, and pituitary tumor."
    )
    st.markdown("**Input:** one JPG or PNG image · **Model input:** 150 × 150 pixels")
    st.markdown("</div>", unsafe_allow_html=True)

if predict_clicked and image is not None:
    if not MODEL_PATH.is_file():
        st.error(
            f"Cannot analyze the image because the model file was not found at "
            f"`{MODEL_PATH}`. Train or provide a compatible Keras model first."
        )
    else:
        with st.spinner("Analyzing scan..."):
            model = load_model(str(MODEL_PATH))
            predictions = np.asarray(model.predict(prepare_image(image), verbose=0))

        if predictions.shape != (1, len(CLASS_NAMES)):
            st.error(
                "The model output does not match the expected four-class "
                f"format. Received shape: {predictions.shape}."
            )
        else:
            scores = predictions[0]
            best_index = int(np.argmax(scores))
            st.write("")
            st.markdown("## Analysis result")
            result_col, confidence_col = st.columns([1, 1], gap="large")
            with result_col:
                st.markdown(
                    '<div class="panel"><div class="result-label">Most likely class</div>'
                    f'<div class="result-value">{readable_label(CLASS_NAMES[best_index])}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )
            with confidence_col:
                st.markdown(
                    '<div class="panel"><div class="result-label">Model confidence</div>'
                    f'<div class="result-value">{scores[best_index]:.1%}</div></div>',
                    unsafe_allow_html=True,
                )
            st.markdown("### Class probabilities")
            st.bar_chart(
                {
                    readable_label(name): float(score)
                    for name, score in zip(CLASS_NAMES, scores)
                },
                horizontal=True,
            )

st.divider()
st.caption(
    "For research and educational use only. This tool is not a medical device "
    "and does not provide a diagnosis. Consult a qualified medical professional."
)
