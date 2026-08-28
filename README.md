# Music Mood Classifier

A machine learning project that predicts a song's mood from its audio characteristics and recommends similar songs based on audio-feature similarity.

The project explores **classification, feature selection, scaling, model comparison, PCA, K-Means clustering, and a Streamlit application**.

---

## Features

*  Predicts song mood: **Calm, Energetic, Happy, or Sad**
*  Compares multiple machine learning models
*  Uses audio features for mood classification
*  Performs PCA dimensionality reduction
*  Explores song groupings using K-Means clustering
*  Recommends similar songs using cosine similarity
*  Provides an interactive Streamlit interface
*  Saves the trained model using Joblib

---

## Machine Learning Workflow

```text
Music Dataset
     ↓
Data Inspection & Cleaning
     ↓
Exploratory Data Analysis
     ↓
Mood Label Creation
     ↓
Feature Selection
     ↓
Feature Scaling
     ↓
Train/Test Split
     ↓
Model Comparison
     ↓
PCA & K-Means Analysis
     ↓
Final Random Forest Model
     ↓
Streamlit Application
     ↓
Mood Prediction + Similar Songs
```

---

## Audio Features

The model uses the following seven audio characteristics:

| Feature          | Description                         |
| ---------------- | ----------------------------------- |
| Energy           | Perceived intensity and activity    |
| Danceability     | How suitable a track is for dancing |
| Tempo            | Estimated beats per minute          |
| Loudness         | Overall loudness of the track       |
| Acousticness     | Likelihood of an acoustic recording |
| Instrumentalness | Likelihood of containing no vocals  |
| Valence          | Musical positivity or mood          |

---

## Mood Categories

The project classifies songs into four categories:

* **Calm**
* **Energetic**
* **Happy**
* **Sad**

---

## Model Comparison

The following classification models were evaluated:

* Random Forest
* K-Nearest Neighbors
* Logistic Regression

### Reduced Feature Experiment

Because the mood labels were derived partly from audio characteristics, an additional reduced-feature experiment was performed to reduce direct overlap between the features and the label-generation process.

| Model               |   Accuracy | Weighted F1 |
| ------------------- | ---------: | ----------: |
| **Random Forest**   | **81.76%** |  **81.53%** |
| KNN                 |     73.21% |      72.85% |
| Logistic Regression |     70.05% |      69.48% |

**Random Forest** performed best in the reduced-feature comparison and was selected as the final model.

---

## PCA Analysis

Principal Component Analysis (PCA) was used to investigate dimensionality reduction.

The original seven audio features were reduced to two principal components.

The Random Forest model using the two PCA components achieved:

* **Accuracy:** 90.19%
* **Weighted F1:** 90.10%

PCA was also used to visualize the structure of the dataset.

---

## K-Means Clustering

K-Means clustering was used to explore whether songs naturally form groups based on their audio characteristics.

Silhouette scores were evaluated for different values of `k`:

|  k | Silhouette Score |
| -: | ---------------: |
|  2 |       **0.3521** |
|  3 |           0.2403 |
|  4 |           0.2537 |
|  5 |           0.2605 |
|  6 |           0.2302 |
|  7 |           0.2188 |
|  8 |           0.2051 |

The strongest natural separation was observed at **k = 2**.

A four-cluster solution was also explored because the project contains four mood categories.

The clusters showed meaningful relationships with the mood labels, although they did not perfectly correspond to the four moods.

---

## Similar Song Recommendations

The application includes a simple **feature-based recommendation system**.

The entered song characteristics are compared with songs in the dataset using **cosine similarity**.

```text
Song Features
     ↓
Standardization
     ↓
Cosine Similarity
     ↓
Top 5 Similar Songs
```

Recommendations are based on similarity across the seven audio features rather than mood alone.

---

## Streamlit Application

The Streamlit application allows users to enter:

* Energy
* Danceability
* Tempo
* Loudness
* Acousticness
* Instrumentalness
* Valence

The application then displays:

1. Predicted mood
2. Mood probabilities
3. Five similar songs

### Application Flow

```text
Audio Characteristics
        ↓
   Random Forest
        ↓
   Predicted Mood
        ↓
 Similarity Search
        ↓
  Top 5 Similar Songs
```

---

## Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Joblib
* Streamlit
* Jupyter Notebook
* Git
* GitHub

---

## Project Structure

```text
music-mood-classifier/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│       └── music_mood.csv
│
├── models/
│   ├── mood_model.pkl
│   └── scaler.pkl
│
├── notebooks/
│   ├── 01_data_inspection.ipynb
│   ├── 02_model_baseline.ipynb
│   ├── 03_model_comparison.ipynb
│   ├── 04_pca.ipynb
│   ├── 05_clustering.ipynb
│   └── 06_final_model.ipynb
│
├── src/
│   ├── predictor.py
│   └── train.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Dataset

The project uses a song audio-feature dataset containing characteristics such as energy, danceability, tempo, loudness, acousticness, instrumentalness, and valence.

The processed dataset used by the project is located at:

```text
data/processed/music_mood.csv
```
---

## Author

**Khushi Panchal**

