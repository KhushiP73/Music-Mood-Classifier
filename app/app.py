import sys
import os
import streamlit as st

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..")
    )
)

from src.predictor import (
    load_model,
    load_data,
    predict_mood,
    find_similar_songs
)

st.set_page_config(
    page_title="Music Mood Classifier",
    page_icon="🎧",
    layout="centered"
)

st.title("🎧 Music Mood Classifier")
st.write(
    "Enter a song's audio characteristics "
    "to predict its mood and find similar songs."
)


model, scaler = load_model()
df = load_data()

st.subheader("Song Characteristics")

energy = st.slider(
    "Energy",
    0.0,
    1.0,
    0.5
)

danceability = st.slider(
    "Danceability",
    0.0,
    1.0,
    0.5
)

tempo = st.slider(
    "Tempo (BPM)",
    40.0,
    220.0,
    120.0
)

loudness = st.slider(
    "Loudness (dB)",
    -60.0,
    5.0,
    -10.0
)

acousticness = st.slider(
    "Acousticness",
    0.0,
    1.0,
    0.5
)

instrumentalness = st.slider(
    "Instrumentalness",
    0.0,
    1.0,
    0.1
)

valence = st.slider(
    "Valence",
    0.0,
    1.0,
    0.5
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

    st.subheader("🎵 Similar Songs")
    similar_songs = find_similar_songs(
        song_features,
        df,
        scaler,
        n=5
    )

    for _, song in similar_songs.iterrows():
        st.write(
            f"**{song['track_name']}**"
        )

        st.caption(
            f"{song['artists']} • "
            f"Mood: {song['mood']} • "
            f"Similarity: "
            f"{song['similarity'] * 100:.1f}%"
        )