import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

FEATURES = [
    "energy",
    "danceability",
    "tempo",
    "loudness",
    "acousticness",
    "instrumentalness",
    "valence"
]

MODEL_PATH = "models/mood_model.pkl"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "data/processed/music_mood.csv"

def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

def load_data():
    return pd.read_csv(DATA_PATH)

def predict_mood(model, scaler, song_features):
    data = pd.DataFrame(
        [song_features],
        columns=FEATURES
    )

    scaled_data = scaler.transform(data)
    prediction = model.predict(scaled_data)[0]
    probabilities = model.predict_proba(scaled_data)[0]

    probability_df = pd.DataFrame({
        "mood": model.classes_,
        "probability": probabilities
    }).sort_values(
        "probability",
        ascending=False
    )

    return prediction, probability_df

def find_similar_songs(
    song_features,
    df,
    scaler,
    n=5
):
    song_data = pd.DataFrame(
        [song_features],
        columns=FEATURES
    )

    scaled_song = scaler.transform(song_data)
    scaled_songs = scaler.transform(df[FEATURES])
    similarities = cosine_similarity(
        scaled_song,
        scaled_songs
    )[0]

    recommendations = df.copy()
    recommendations["similarity"] = similarities

    return recommendations.sort_values(
        "similarity",
        ascending=False
    ).head(n)