import io
import os
from datetime import datetime

import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import tensorflow_hub as hub


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Edge-Aura | Sound Classification",
    page_icon="🔊",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "edge_aura_v2.pkl")
YAMNET_URL = "https://tfhub.dev/google/yamnet/1"
SAMPLE_RATE = 16000

CLASS_DETAILS = {
    "car_horn": ("Car Horn", "Vehicle horn or honking sound"),
    "clock_alarm": ("Clock Alarm", "Alarm or clock ringing"),
    "crying_baby": ("Crying Baby", "Infant crying sound"),
    "dog": ("Dog", "Dog barking or vocalisation"),
    "door_wood_knock": ("Wooden Door Knock", "Knocking on a wooden door"),
    "footsteps": ("Footsteps", "People walking or footsteps"),
    "glass_breaking": ("Glass Breaking", "Glass shattering sound"),
    "siren": ("Siren", "Emergency or warning siren"),
}

# ---------------------------------------------------------
# Styling - clean academic project interface
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: #f5f7fb;
    }
    [data-testid="stHeader"] {
        background: rgba(245,247,251,0.92);
    }
    .block-container {
        padding-top: 1.7rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }
    .hero {
        background: linear-gradient(115deg, #142b4a 0%, #1d5270 100%);
        padding: 1.65rem 1.8rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .hero h1 {
        color: white;
        font-size: 2.15rem;
        margin: 0 0 0.35rem 0;
        font-weight: 750;
    }
    .hero p {
        color: #dceaf4;
        margin: 0;
        font-size: 1rem;
    }
    .section-card {
        background: white;
        border: 1px solid #e4eaf1;
        border-radius: 13px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.9rem;
    }
    .result-label {
        color: #64748b;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }
    .result-name {
        color: #173b5e;
        font-size: 1.9rem;
        font-weight: 750;
        margin: 0.15rem 0 0.2rem 0;
    }
    .small-muted {
        color: #64748b;
        font-size: 0.88rem;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #e4eaf1;
        padding: 0.8rem 1rem;
        border-radius: 12px;
    }
    div.stButton > button[kind="primary"] {
        background: #1d607e;
        border: 0;
        border-radius: 9px;
        font-weight: 650;
        min-height: 2.7rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #174b65;
        border: 0;
    }
    [data-testid="stSidebar"] {
        background: #edf2f8;
    }
    h2, h3 {
        color: #193b5b;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Load model and YAMNet once per session
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading the trained Edge-Aura model...")
def load_classifier():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "edge_aura_v2.pkl was not found. Keep it in the same folder as app_v2.py."
        )
    return joblib.load(MODEL_PATH)


@st.cache_resource(show_spinner="Loading YAMNet audio feature extractor...")
def load_yamnet():
    return hub.load(YAMNET_URL)


def extract_features(audio_bytes, yamnet_model):
    """Extract the same YAMNet mean/std features used during model training."""
    audio_file = io.BytesIO(audio_bytes)
    waveform, _ = librosa.load(audio_file, sr=SAMPLE_RATE, mono=True)

    if waveform.size == 0:
        raise ValueError("The selected audio file is empty or could not be read.")

    if len(waveform) < int(0.5 * SAMPLE_RATE):
        raise ValueError("Please provide an audio recording of at least 0.5 seconds.")

    waveform = np.asarray(waveform, dtype=np.float32)
    waveform = np.clip(waveform, -1.0, 1.0)

    _, embeddings, _ = yamnet_model(tf.convert_to_tensor(waveform))
    embeddings = embeddings.numpy()

    mean_features = np.mean(embeddings, axis=0)
    std_features = np.std(embeddings, axis=0)

    features = np.concatenate([mean_features, std_features]).astype(np.float32)
    return features.reshape(1, -1)


def readable_class(class_name):
    return CLASS_DETAILS.get(
        str(class_name),
        (str(class_name).replace("_", " ").title(), "Environmental sound"),
    )


def classify_audio(audio_bytes, filename, classifier, yamnet_model):
    features = extract_features(audio_bytes, yamnet_model)
    model = classifier["model"]
    encoder = classifier["label_encoder"]

    predicted_encoded = int(model.predict(features)[0])
    predicted_class = str(encoder.inverse_transform([predicted_encoded])[0])

    probabilities = model.predict_proba(features)[0]
    encoded_classes = model.classes_.astype(int)
    class_names = encoder.inverse_transform(encoded_classes)

    ranking = sorted(
        zip(class_names, probabilities),
        key=lambda item: item[1],
        reverse=True,
    )

    return {
        "filename": filename,
        "prediction": predicted_class,
        "ranking": [(str(name), float(prob)) for name, prob in ranking],
        "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🔊 Edge-Aura")
    st.caption("Environmental Sound Classification")
    st.divider()
    st.markdown("### Project information")
    st.write("**Model:** YAMNet + SVM")
    st.write("**Audio rate:** 16 kHz")
    st.write("**Feature size:** 2,048")
    st.write("**Sound categories:** 8")
    st.divider()
    st.markdown("### Supported sounds")
    for class_name in CLASS_DETAILS:
        st.write("•", readable_class(class_name)[0])
    st.divider()
    st.caption("AI & Data Science | Minor Project")


# ---------------------------------------------------------
# Main header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>Edge-Aura</h1>
        <p>Environmental Sound Classification System</p>
        <p style="margin-top:0.55rem;font-size:0.88rem;">
            Identify common environmental sounds using a deep audio feature extractor
            and a machine learning classifier.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Model summary
try:
    classifier = load_classifier()
except Exception as exc:
    st.error(f"Unable to load the model: {exc}")
    st.info(
        "Place edge_aura_v2.pkl in the same folder as app_v2.py, "
        "then restart the application."
    )
    st.stop()

metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric("Model test accuracy", f"{classifier.get('test_accuracy', 0) * 100:.2f}%")
metric_col2.metric("Macro F1-score", f"{classifier.get('test_macro_f1', 0) * 100:.2f}%")
metric_col3.metric("Supported categories", len(classifier.get("categories", [])))

st.caption(
    "The accuracy and F1-score shown above are the saved evaluation results "
    "on the model's held-out test set. They do not guarantee the same accuracy "
    "for every real-world recording."
)

st.divider()
st.header("Analyze an audio sample")
st.write("Upload an audio file or record a short sound using your device microphone.")

upload_tab, record_tab = st.tabs(["📁 Upload audio", "🎙️ Record audio"])

audio_bytes = None
audio_name = None

with upload_tab:
    uploaded_file = st.file_uploader(
        "Choose an audio file",
        type=["wav", "mp3", "ogg", "flac", "m4a"],
        help="For best results, use a clear recording containing one main sound.",
    )
    if uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        audio_name = uploaded_file.name
        st.audio(audio_bytes)

with record_tab:
    recorded_audio = st.audio_input("Record an environmental sound")
    if recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        audio_name = "Microphone recording"
        st.audio(audio_bytes)

analyze_col, clear_col = st.columns([1, 5])
with analyze_col:
    analyze_clicked = st.button(
        "Analyze sound",
        type="primary",
        use_container_width=True,
        disabled=audio_bytes is None,
    )
with clear_col:
    st.caption("Select or record audio first, then click Analyze sound.")

if "history" not in st.session_state:
    st.session_state.history = []

if analyze_clicked and audio_bytes is not None:
    try:
        yamnet_model = load_yamnet()
        with st.spinner("Analyzing audio..."):
            result = classify_audio(audio_bytes, audio_name, classifier, yamnet_model)
        st.session_state.latest_result = result
        st.session_state.history.insert(0, result)
        st.success("Audio analysis completed.")
    except Exception as exc:
        st.error(f"Could not analyze this audio: {exc}")
        st.info(
            "Try a clear audio clip in WAV or MP3 format. "
            "If the issue continues, check that the required packages are installed."
        )

# ---------------------------------------------------------
# Prediction result
# ---------------------------------------------------------
if "latest_result" in st.session_state:
    result = st.session_state.latest_result
    predicted_name, predicted_description = readable_class(result["prediction"])

    st.divider()
    st.header("Classification result")

    result_left, result_right = st.columns([1.05, 1.4], gap="large")

    with result_left:
        st.markdown(
            f"""
            <div class="section-card">
                <div class="result-label">Predicted sound</div>
                <div class="result-name">{predicted_name}</div>
                <div class="small-muted">{predicted_description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("**Audio analyzed**")
        st.write(result["filename"])
        st.caption(f"Analysis time: {result['time']}")

    with result_right:
        st.markdown("**Top predictions**")
        for class_name, probability in result["ranking"][:3]:
            display_name = readable_class(class_name)[0]
            st.write(f"**{display_name}** — {probability * 100:.1f}%")
            st.progress(float(probability))

    st.caption(
        "Prediction percentages are the SVM model's probability estimates. "
        "They should be interpreted as model scores, not as a guarantee."
    )


# ---------------------------------------------------------
# Detection history
# ---------------------------------------------------------
st.divider()
st.header("Recent detection history")

if st.session_state.history:
    history_rows = []
    for item in st.session_state.history:
        history_rows.append(
            {
                "Date and time": item["time"],
                "Audio file": item["filename"],
                "Predicted sound": readable_class(item["prediction"])[0],
                "Top prediction score": f"{item['ranking'][0][1] * 100:.1f}%",
            }
        )

    history_df = pd.DataFrame(history_rows)
    st.dataframe(history_df, use_container_width=True, hide_index=True)

    csv_data = history_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download detection history (CSV)",
        data=csv_data,
        file_name="edge_aura_detection_history.csv",
        mime="text/csv",
    )
else:
    st.info("Your analyzed audio samples will appear here.")

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.divider()
st.caption(
    "Edge-Aura is an academic environmental sound classification project. "
    "The system currently recognizes eight predefined sound categories."
)
