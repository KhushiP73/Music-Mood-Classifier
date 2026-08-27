import joblib
import pandas as pd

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

def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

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