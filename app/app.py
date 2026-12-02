"""Streamlit inference app for FlowerVision AI."""

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image, UnidentifiedImageError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "flower_model.keras"
CLASS_NAMES = ["Daisy", "Dandelion", "Roses", "Sunflowers", "Tulips"]
IMAGE_SIZE = (224, 224)


@st.cache_resource(show_spinner="Loading FlowerVision model...")
def load_model(model_path: str) -> tf.keras.Model:
    """Load the trained Keras model once per app process."""
    return tf.keras.models.load_model(model_path)


def prepare_image(image: Image.Image) -> np.ndarray:
    """Resize an RGB image and scale pixels to [0, 255].

    The model graph includes MobileNetV2 preprocess_input, so the app must
    provide RGB pixel values in [0, 255], just like the training pipeline.
    """
    image = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)


st.set_page_config(page_title="FlowerVision AI", page_icon="🌼", layout="centered")
st.title("🌼 FlowerVision AI")
st.write("Upload a flower photo to see which of five flower categories the model predicts.")
st.caption("Categories: Daisy · Dandelion · Roses · Sunflowers · Tulips")

uploaded_file = st.file_uploader("Choose a flower image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
        image.verify()
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        st.error("This file could not be read as a valid JPG, JPEG, or PNG image.")
    else:
        st.image(image, caption="Uploaded image", use_container_width=True)
        if not MODEL_PATH.is_file():
            st.error(
                "The trained model is missing. Train it using the Colab notebook, "
                "then place `flower_model.keras` in the project’s `models` folder. "
                "See the README for download steps."
            )
        else:
            try:
                model = load_model(str(MODEL_PATH))
                probabilities = np.asarray(model.predict(prepare_image(image), verbose=0))[0]
                if probabilities.shape != (len(CLASS_NAMES),):
                    raise ValueError(
                        f"Expected {len(CLASS_NAMES)} class probabilities, got {probabilities.shape}."
                    )
                best_index = int(np.argmax(probabilities))
                st.subheader(f"Prediction: {CLASS_NAMES[best_index]}")
                st.metric("Confidence", f"{probabilities[best_index]:.1%}")
                st.write("Class probabilities")
                fig, ax = plt.subplots(figsize=(8, 3.5))
                ax.bar(CLASS_NAMES, probabilities, color="#de8b45")
                ax.set_ylabel("Probability")
                ax.set_ylim(0, 1)
                ax.tick_params(axis="x", rotation=20)
                fig.tight_layout()
                st.pyplot(fig, clear_figure=True)
                st.dataframe(
                    {
                        "Flower category": CLASS_NAMES,
                        "Probability": [f"{p:.1%}" for p in probabilities],
                    },
                    hide_index=True,
                    use_container_width=True,
                )
            except Exception as exc:  # Keep an inference/library error from crashing the UI.
                st.error(f"Prediction could not be completed: {exc}")

