import numpy as np
import pandas as pd
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import CountVectorizer

# Path to model and vectorizer
MODEL_PATH = "ml/model_nb.pkl"
VECTORIZER_PATH = "ml/vectorizer.pkl"

def train_basic_model():
    """Train a simple disease prediction model on synthetic data."""
    data = {
        "symptoms": [
            "fever cough headache",
            "chest pain difficulty breathing",
            "vomiting diarrhea stomach pain",
            "fatigue joint pain rash",
            "sore throat runny nose cough",
            "dizziness fainting weakness",
            "back pain neck stiffness"
        ],
        "disease": [
            "Flu",
            "Heart Attack",
            "Food Poisoning",
            "Dengue",
            "Common Cold",
            "Low Blood Pressure",
            "Meningitis"
        ]
    }

    df = pd.DataFrame(data)
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df["symptoms"])
    y = df["disease"]

    model = MultinomialNB()
    model.fit(X, y)

    # Save both
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("✅ Model and vectorizer saved!")

def predict_disease(symptoms):
    """Predict disease based on symptoms."""
    try:
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)
    except:
        train_basic_model()
        model = joblib.load(MODEL_PATH)
        vectorizer = joblib.load(VECTORIZER_PATH)

    if isinstance(symptoms, list):
        symptoms = " ".join(symptoms)

    X_input = vectorizer.transform([symptoms])
    pred = model.predict(X_input)[0]
    proba = np.max(model.predict_proba(X_input)) * 100
    return pred, round(proba, 2)
