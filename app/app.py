import sys
import os
import streamlit as st
import pandas as pd

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from src.predictor import load_model, predict_mood

st.set_page_config(
    page_title="Music Mood Classifier",
    page_icon="🎧",
    layout="centered"
)

st.title("🎧 Music Mood Classifier")
st.write(
    "Enter a song's audio characteristics "
    "to predict its mood."
)

model, scaler = load_model()

st.subheader("Song Characteristics")
energy = st.slider(
    "Energy",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

danceability = st.slider(
    "Danceability",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

tempo = st.slider(
    "Tempo (BPM)",
    min_value=40.0,
    max_value=220.0,
    value=120.0
)

loudness = st.slider(
    "Loudness (dB)",
    min_value=-60.0,
    max_value=5.0,
    value=-10.0
)

acousticness = st.slider(
    "Acousticness",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)

instrumentalness = st.slider(
    "Instrumentalness",
    min_value=0.0,
    max_value=1.0,
    value=0.1
)

valence = st.slider(
    "Valence",
    min_value=0.0,
    max_value=1.0,
    value=0.5
)


if st.button("Predict Mood"):

    song_features = {
        "energy": energy,
        "danceability": danceability,
        "tempo": tempo,
        "loudness": loudness,
        "acousticness": acousticness,
        "instrumentalness": instrumentalness,
        "valence": valence
    }

    prediction, probabilities = predict_mood(
        model,
        scaler,
        song_features
    )

    st.success(
        f"Predicted Mood: {prediction}"
    )

    st.subheader("Mood Probabilities")

    probabilities["probability"] = (
        probabilities["probability"] * 100
    )

    probabilities = probabilities.rename(
        columns={
            "mood": "Mood",
            "probability": "Probability (%)"
        }
    )

    st.dataframe(
        probabilities,
        hide_index=True
    )