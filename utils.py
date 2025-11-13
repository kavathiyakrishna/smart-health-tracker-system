import numpy as np
from scipy.special import expit
import tempfile
import os
import random
import re
from ml.model import predict_disease


def compute_phi(age, symptoms, notes=""):
    """
    Simple PHI: base 70, minus penalty for number of symptoms and age factors and keyword stress.
    Returns 0..100.
    """
    base = 70.0
    penalty = len(symptoms) * 6.0
    if age > 65:
        penalty += 8.0
    # crude stress detection
    if any(k in notes.lower() for k in ["stress","anx","depress","tired","exhaust"]):
        penalty += 5.0
    phi = base - penalty
    phi = max(0.0, min(100.0, phi))
    return phi

def emergency_check(symptoms):
    red_flags = {"chest_pain","shortness_of_breath","unconsciousness","severe_bleeding"}
    return len(set(symptoms).intersection(red_flags)) > 0

def generate_rule_based_advice(symptoms, age, gender, notes="", phi=50, voice_sentiment=None):
    advice = []
    # Basic condition-aware guidance
    if "fever" in symptoms:
        advice.append("Take temperature regularly; stay hydrated; rest. If temp > 38.5°C (101.3°F) or lasts >48 hours, see a doctor.")
    if "cough" in symptoms and "shortness_of_breath" in symptoms:
        advice.append("Combined cough + breath difficulty: seek medical evaluation.")
    if "loss_of_smell" in symptoms or "loss_of_taste" in symptoms:
        advice.append("Monitor symptoms and consider COVID-19 testing as per local guidance.")
    if "nausea" in symptoms or "vomiting" in symptoms:
        advice.append("Sip oral rehydration solution; avoid solid food until nausea subsides.")
    if voice_sentiment and "high_stress" in voice_sentiment:
        advice.append("Sentiment analysis indicates stress — try a 10-minute breathing exercise and consider mental health support if persistent.")
    # PHI-specific
    if phi < 50:
        advice.append("Your PHI suggests low resilience. Prioritize sleep and hydration; track symptoms daily.")
    # generic
    advice.append("If symptoms worsen or you have concerns, contact a healthcare professional.")
    return advice

# Optional: placeholder for voice analysis (you can call transformer models here)
def analyze_voice_sentiment(file_like):
    # file_like is a stream buffer from Streamlit; for the demo we will return a dummy result
    # Hook point: run speech-to-text then sentiment analysis; or use prosody model to detect stress
    return "neutral"

# ------------------------------
# 1️⃣  Compute Personalized Health Index (PHI)
# ------------------------------
def compute_phi(age=None, symptoms=None, notes=None):
    base = 100
    if not symptoms and not notes:
        return base

    # Normalize symptoms into a string
    if isinstance(symptoms, list):
        symptom_list = [s.lower().strip() for s in symptoms]
    elif isinstance(symptoms, str):
        symptom_list = symptoms.lower().split(",")
    else:
        symptom_list = []

    severity = {
        "fever": 10, "cough": 8, "pain": 6, "fatigue": 7,
        "vomiting": 9, "dizziness": 8, "chest": 15,
        "breathing": 15, "bleeding": 12
    }

    total_penalty = 0
    for s in symptom_list:
        for key, weight in severity.items():
            if key in s:
                total_penalty += weight

    # Optional: notes-based penalty
    if notes:
        text = notes.lower()
        if any(k in text for k in ["tired", "stress", "sleep", "depressed", "anxious"]):
            total_penalty += 5

    # Age adjustment
    if age:
        total_penalty += (age // 20) * 5

    phi = max(10, base - total_penalty + random.randint(-5, 5))
    return round(phi, 2)



# ------------------------------
# 2️⃣  Rule-Based Health Advice
# ------------------------------
def generate_rule_based_advice(symptoms, age=None, gender=None, notes=None, phi=None, voice_sentiment=None):
    advice = []

    # Convert list to lowercase text
    if isinstance(symptoms, list):
        s = " ".join(symptoms).lower()
    elif isinstance(symptoms, str):
        s = symptoms.lower()
    else:
        s = ""

    # Rule-based logic
    if "fever" in s:
        advice.append("Stay hydrated and monitor your temperature regularly.")
    if "cough" in s:
        advice.append("Avoid cold drinks and rest your throat.")
    if "pain" in s:
        advice.append("Take mild painkillers if necessary and rest.")
    if "chest pain" in s or "difficulty breathing" in s:
        advice.append("Seek emergency care immediately.")
    if "vomiting" in s:
        advice.append("Drink electrolyte solutions to prevent dehydration.")

    # Notes-based logic (new)
    if notes:
        n = notes.lower()
        if "stress" in n or "anxiety" in n:
            advice.append("Try breathing exercises or relaxation techniques.")
        if "sleep" in n:
            advice.append("Maintain a consistent sleep schedule.")

    # AI-based PHI insight
    if phi is not None:
        if phi < 50:
            advice.append("Your overall health indicator is low. Consider consulting a doctor soon.")
        elif phi < 75:
            advice.append("You might want to monitor your condition and rest well.")
        else:
            advice.append("Your health indicator seems stable.")

    # Sentiment-based layer
    if voice_sentiment and "negative" in voice_sentiment.lower():
        advice.append("You sound a bit stressed. Try to relax and breathe deeply.")

    return advice

# ------------------------------
# 3️⃣  Emergency Checker
# ------------------------------
def emergency_check(symptoms):
    """
    Detect if input suggests a possible emergency.
    Handles both string and list symptom inputs safely.
    """
    if not symptoms:
        return False

    emergency_keywords = [
        "unconscious", "chest pain", "severe bleeding",
        "difficulty breathing", "heart", "stroke", "faint"
    ]

    # Normalize input: convert list -> string or handle plain string
    if isinstance(symptoms, list):
        s = " ".join(symptoms).lower()
    elif isinstance(symptoms, str):
        s = symptoms.lower()
    else:
        return False

    return any(kw in s for kw in emergency_keywords)


# ------------------------------
# 4️⃣  Voice Sentiment Analysis (Stub)
# ------------------------------
def analyze_voice_sentiment(file_path):
    """
    Placeholder function for analyzing emotion from a voice file.
    Later you can integrate librosa or a transformer model.
    """
    # This is a simulated placeholder — returns a random sentiment.
    sentiments = ["calm", "stressed", "sad", "neutral"]
    chosen = random.choice(sentiments)
    score = round(np.random.uniform(0.3, 0.9), 2)
    return {"sentiment": chosen, "confidence": score}


