import streamlit as st
import numpy as np
import joblib
from scipy.signal import butter, lfilter
import json
import time
import os

st.set_page_config(page_title="EEG Emotion Tracker", layout="centered")

st.title("🧠 EEG Emotion Tracker")
st.write("Upload EEG data and get automatic results with recommendations.")

# -----------------------
# 1️⃣ Load Models
# -----------------------
emotion_model = joblib.load("eeg_emotion_model.pkl")
focus_model   = joblib.load("eeg_focus_model.pkl")
stress_model  = joblib.load("eeg_stress_model.pkl")
disease_model = joblib.load("eeg_disease_model.pkl")

# -----------------------
# 2️⃣ Preprocessing
# -----------------------
def bandpass_filter(data, low=0.5, high=50, fs=250, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [low/nyq, high/nyq], btype='band')
    return lfilter(b, a, data, axis=1)

def extract_features(eeg_data):
    filtered = bandpass_filter(eeg_data)
    features = []
    for ch in filtered:
        features.append(float(np.mean(ch)))
        features.append(float(np.std(ch)))
    return np.array(features)

# -----------------------
# 3️⃣ Detection
# -----------------------
def detect_all(eeg_data):
    features = extract_features(eeg_data).reshape(1, -1)
    return {
        "emotion": str(emotion_model.predict(features)[0]),
        "focus": str(focus_model.predict(features)[0]),
        "stress": str(stress_model.predict(features)[0]),
        "disease_flag": int(disease_model.predict(features)[0]),
        "timestamp": float(time.time())
    }

# -----------------------
# 4️⃣ Recommendations
# -----------------------
def generate_recommendations(results):
    recs = {}
    emo = results["emotion"].lower()
    if emo == "sad":
        recs["emotion"] = "Mood is low. Try meditation, music, walking outside."
    elif emo == "happy":
        recs["emotion"] = "Mood is positive. Maintain hobbies and healthy routine."
    elif emo == "neutral":
        recs["emotion"] = "Mood is stable. Keep healthy lifestyle."
    elif emo == "stressed":
        recs["emotion"] = "You feel stressed. Practice deep breathing or yoga."

    foc = results["focus"].lower()
    if foc == "focused":
        recs["focus"] = "Attention is good. Keep practicing focused tasks."
    else:
        recs["focus"] = "Attention is low. Try Pomodoro technique or brain exercises."

    stress = results["stress"].lower()
    if stress == "low":
        recs["stress"] = "Stress is low. Maintain healthy habits."
    elif stress == "medium":
        recs["stress"] = "Stress is moderate. Take breaks and practice breathing exercises."
    else:
        recs["stress"] = "Stress is high. Consider relaxation, sleep, and reduce workload."

    if results["disease_flag"] == 0:
        recs["disease_flag"] = "EEG is normal. Continue healthy activities."
    else:
        recs["disease_flag"] = "EEG shows abnormality. Consult a neurologist."

    return recs

# -----------------------
# 5️⃣ File Upload
# -----------------------
uploaded_file = st.file_uploader("Upload your EEG .npy file", type=["npy"])

if uploaded_file is not None:
    eeg_data = np.load(uploaded_file)
    
    if len(eeg_data.shape) != 2:
        st.error("❌ Invalid EEG data shape. Expected (channels, samples).")
    else:
        results = detect_all(eeg_data)
        recs = generate_recommendations(results)

        st.subheader("🎯 Automatic EEG Results")
        st.json(results)

        st.subheader("💡 Recommendations / Exercises")
        st.json(recs)

        # Save results locally
        results_filename = f"user_results_{int(time.time())}.json"
        with open(results_filename, "w") as f:
            json.dump(results, f, indent=4)
        st.success(f"✅ Results saved locally as {results_filename}")
