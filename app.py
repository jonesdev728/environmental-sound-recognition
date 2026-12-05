
from pathlib import Path
import json
import tempfile

import librosa
import numpy as np
import streamlit as st
import torch
from src.preprocessing import preprocess_file
from src.model import SoundCNN


# Application settings
SAMPLE_RATE = 22050
DURATION = 4
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

MODEL_PATH = Path("models/environmental_sound_cnn.pth")

CLASS_NAMES = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music",
]


@st.cache_resource
def load_model():
    model = SoundCNN()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    # Support either a saved state dictionary
    # or a checkpoint containing model_state_dict.
    if "model_state_dict" in checkpoint:
        checkpoint = checkpoint["model_state_dict"]

    model.load_state_dict(checkpoint)
    model.eval()

    return model


def preprocess_audio(audio_bytes, extension):
    """Use the same preprocessing pipeline as training."""

    with tempfile.NamedTemporaryFile(
        suffix=extension,
        delete=False
    ) as temp_file:
        temp_file.write(audio_bytes)
        temp_path = Path(temp_file.name)

    try:
        # Use the shared preprocessing function.
        tensor = preprocess_file(str(temp_path))

        # Add the batch dimension for CNN inference.
        return tensor.unsqueeze(0)

    finally:
        temp_path.unlink(missing_ok=True)


def predict_sound(model, tensor):
    with torch.no_grad():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]

    predicted_index = torch.argmax(probabilities).item()
    confidence = probabilities[predicted_index].item()

    return predicted_index, confidence, probabilities


# Streamlit interface
st.set_page_config(
    page_title="Environmental Sound Recognition",
    page_icon="🔊",
    layout="centered"
)

st.title("🔊 Environmental Sound Recognition")
st.info(
    "This application uses a Convolutional Neural Network "
    "(CNN) trained on the UrbanSound8K dataset to identify "
    "10 different environmental sounds."
)
with st.expander("How to Use This Application"):
    st.write("""
    1. Upload a WAV, MP3, or FLAC audio recording.
    2. Listen to the uploaded recording.
    3. Click **Classify Sound**.
    4. View the predicted category and confidence score.
    5. Examine the scores for all 10 sound categories.
    """)


st.divider()

uploaded_file = st.file_uploader(
    "Choose an audio recording",
    type=["wav", "mp3", "flac"]
)

if uploaded_file is not None:
    st.subheader("Uploaded Audio")

    audio_bytes = uploaded_file.getvalue()
    st.audio(audio_bytes)

    if st.button("Classify Sound", type="primary"):
        if not MODEL_PATH.exists():
            st.error(
                "Trained model not found. "
                "Check the models folder."
            )
        else:
            try:
                with st.spinner("Analyzing recording..."):
                    model = load_model()

                    tensor = preprocess_audio(
                        audio_bytes,
                        Path(uploaded_file.name).suffix.lower()
                    )

                    index, confidence, probabilities = predict_sound(
                        model, tensor
                    )

                prediction = CLASS_NAMES[index].replace("_", " ")

                st.success("Analysis complete!")

                st.subheader("Prediction")
                st.metric("Detected Sound", prediction.title())
                st.metric(
                    "Model Confidence",
                    f"{confidence * 100:.1f}%"
                )

                st.subheader("All Category Scores")

                scores = {
                    CLASS_NAMES[i].replace("_", " ").title():
                    float(probabilities[i]) * 100
                    for i in range(len(CLASS_NAMES))
                }

                st.bar_chart(scores, horizontal=True)

            except Exception as error:
                st.error(f"Error analyzing audio: {error}")

st.divider()
st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Test Accuracy", "80.4%")

with col2:
    st.metric("Sound Categories", "10")

with col3:
    st.metric("Test Recordings", "837")

st.caption(
    "The model was trained using UrbanSound8K. "
    "Performance may vary on recordings outside the dataset."
)