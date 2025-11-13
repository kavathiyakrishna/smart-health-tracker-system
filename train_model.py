import pandas as pd
import numpy as np
import joblib
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os

# File paths
DATA_PATH = "ml/dataset.csv"
DESC_PATH = "ml/symptom_description.csv"
PREC_PATH = "ml/symptom_precaution.csv"
SEV_PATH = "ml/symptom_severity.csv"
MODEL_PATH = "models/symptom_model.joblib"

os.makedirs("models", exist_ok=True)

def load_datasets():
    dataset = pd.read_csv(DATA_PATH)
    desc = pd.read_csv(DESC_PATH)
    prec = pd.read_csv(PREC_PATH)
    sev = pd.read_csv(SEV_PATH)
    return dataset, desc, prec, sev

def prepare_data(dataset):
    dataset = dataset.fillna('')
    X = dataset.drop(columns=["Disease"])
    y = dataset["Disease"]
    symptom_lists = X.apply(lambda row: [sym for sym in row if sym != ""], axis=1)
    mlb = MultiLabelBinarizer()
    X_encoded = mlb.fit_transform(symptom_lists)
    return X_encoded, y, mlb

def train_model():
    dataset, desc, prec, sev = load_datasets()
    X, y, mlb = prepare_data(dataset)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"✅ Model trained successfully! Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))

    joblib.dump({
        "model": model,
        "mlb": mlb,
        "desc": desc,
        "prec": prec,
        "sev": sev
    }, MODEL_PATH)

    print(f"💾 Saved model and metadata to {MODEL_PATH}")

if __name__ == "__main__":
    train_model()
