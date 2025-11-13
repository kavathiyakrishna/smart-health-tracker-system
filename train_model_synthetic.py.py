import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

os.makedirs('../models', exist_ok=True)

# --- Create synthetic dataset (fast demo)
symptom_pool = [
    "fever","cough","sore_throat","shortness_of_breath","fatigue",
    "headache","nausea","vomiting","diarrhea","chest_pain",
    "dizziness","runny_nose","loss_of_smell","loss_of_taste","rash"
]

# Map some symptom sets to diseases (toy)
disease_templates = {
    "Common Cold": ["cough","runny_nose","sore_throat"],
    "Flu": ["fever","cough","headache","fatigue"],
    "COVID-19": ["fever","cough","loss_of_smell","loss_of_taste","shortness_of_breath"],
    "Food Poisoning": ["nausea","vomiting","diarrhea","fever"],
    "Migraine": ["headache","nausea","vomiting","sensitivity_to_light"],
    "Cardiac Event": ["chest_pain","shortness_of_breath","dizziness","sweating"]
}

# Generate examples
rows = []
rng = np.random.default_rng(42)
for _ in range(2000):
    # choose disease or healthy
    if rng.random() < 0.8:
        disease = rng.choice(list(disease_templates.keys()))
        base = set(disease_templates[disease])
        # randomly add noise symptoms
        extras = set(rng.choice(symptom_pool, size=rng.integers(0,3), replace=False))
        symptoms = list(base.union(extras))
    else:
        disease = "Healthy"
        symptoms = list(rng.choice(symptom_pool, size=rng.integers(0,3), replace=False))
    rows.append({"symptoms": ";".join(symptoms), "disease": disease})

df = pd.DataFrame(rows)
# Some cleanup: remove unknown symptom tokens
df['symptom_list'] = df['symptoms'].str.split(';')

# Binarize symptoms
mlb = MultiLabelBinarizer(classes=symptom_pool)
X = mlb.fit_transform(df['symptom_list'])
y = df['disease']

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
print(classification_report(y_test, pred))

# Save model + encoder
joblib.dump({
    "model": clf,
    "mlb": mlb
}, "../models/symptom_model.joblib")

print("Saved model to ../models/symptom_model.joblib")
