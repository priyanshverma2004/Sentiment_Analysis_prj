# ==============================
# Sentiment Analysis Web App
# ==============================

import streamlit as st
import joblib
import os
import numpy as np

# ------------------------------
# Page Config
# ------------------------------
st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="📝",
    layout="centered"
)

st.title("📝 Sentiment Analysis App")
st.write("Enter text to classify it as Positive or Negative.")

# ------------------------------
# Load Model Safely
# ------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "sentiment_model.pkl")

if not os.path.exists(model_path):
    st.error("❌ Model file not found! Please train the model first.")
    st.stop()

model = joblib.load(model_path)

# ------------------------------
# User Input
# ------------------------------
user_input = st.text_area(
    "Enter your text here:",
    height=150,
    placeholder="Example: I really love this product!"
)

# ------------------------------
# Predict Button
# ------------------------------
if st.button("🔍 Analyze Sentiment"):

    if user_input.strip() == "":
        st.warning("⚠ Please enter some text.")
    else:
        prediction = model.predict([user_input])[0]
        probabilities = model.predict_proba([user_input])[0]

        confidence = np.max(probabilities) * 100

        st.subheader("Prediction Result")

        if prediction == "positive":
            st.success("😊 Positive Sentiment")
        else:
            st.error("😡 Negative Sentiment")

        st.write(f"Confidence: {round(confidence, 2)}%")

        # Show probability breakdown
        st.subheader("Probability Distribution")
        st.write({
            "Positive": round(probabilities[list(model.classes_).index("positive")] * 100, 2),
            "Negative": round(probabilities[list(model.classes_).index("negative")] * 100, 2)
        })

        st.progress(int(confidence))
