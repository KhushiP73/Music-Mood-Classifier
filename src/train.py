import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

FEATURES = [
    "energy",
    "danceability",
    "tempo",
    "loudness",
    "acousticness",
    "instrumentalness",
    "valence"
]

DATA_PATH = "data/processed/music_mood.csv"
MODEL_DIR = "models"

def train_model():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df["mood"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_scaled, y_train)

    os.makedirs(MODEL_DIR, exist_ok=True)

    joblib.dump(
        model,
        f"{MODEL_DIR}/mood_model.pkl"
    )

    joblib.dump(
        scaler,
        f"{MODEL_DIR}/scaler.pkl"
    )

    print("Model saved successfully.")

if __name__ == "__main__":
    train_model()