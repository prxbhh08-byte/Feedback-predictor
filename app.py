import streamlit as st
import pandas as pd
import random
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(page_title="Feedback Predictor", layout="centered")

st.title("🎓 Institute Feedback Predictor")
st.markdown("Smart ML-powered system to analyze student experience")

# ==============================
# CACHE MODEL (IMPORTANT)
# ==============================
@st.cache_resource
def train_model():
    RATINGS = [1, 2, 3, 4, 5]
    WEIGHTS = [0.05, 0.10, 0.20, 0.40, 0.25]

    def score_to_label(avg):
        if avg >= 4.5: return "Excellent"
        elif avg >= 3.5: return "Very Good"
        elif avg >= 2.5: return "Good"
        elif avg >= 1.8: return "Fair"
        elif avg >= 1.2: return "Poor"
        else: return "Negative"

    data = []
    for _ in range(200):
        q = [random.choices(RATINGS, weights=WEIGHTS)[0] for _ in range(5)]
        avg = sum(q) / 5
        label = score_to_label(avg)
        data.append(q + [label])

    df = pd.DataFrame(data, columns=[
        "faculty", "placement", "facilities", "fee", "campus", "label"
    ])

    X = df.drop("label", axis=1)
    y = df["label"]

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    return model


model = train_model()

# ==============================
# USER INPUT
# ==============================
st.subheader("📥 Enter Your Ratings")

faculty = st.slider("Faculty Quality", 1, 5, 0)
placement = st.slider("Placement Support", 1, 5, 3)
facilities = st.slider("Facilities", 1, 5, 3)
fee = st.slider("Fee Value", 1, 5, 3)
campus = st.slider("Campus Life", 1, 5, 3)

ratings = [faculty, placement, facilities, fee, campus]

# ==============================
# PREDICTION
# ==============================
if st.button("🚀 Predict Experience"):
    
    input_df = pd.DataFrame([ratings],
                           columns=["faculty", "placement", "facilities", "fee", "campus"])

    prediction = model.predict(input_df)[0]
    confidence = max(model.predict_proba(input_df)[0]) * 100
    avg_score = sum(ratings) / 5

    # ==============================
    # EMOJI FEEDBACK
    # ==============================
    emoji_map = {
        "Excellent": "🌟",
        "Very Good": "😊",
        "Good": "👍",
        "Fair": "😐",
        "Poor": "😕",
        "Negative": "😠"
    }

    st.success(f"{emoji_map.get(prediction, '')} Prediction: {prediction}")
    st.info(f"Confidence: {confidence:.2f}%")
    st.write(f"Average Score: {avg_score:.2f}")

    # ==============================
    # BAR CHART
    # ==============================
    chart_df = pd.DataFrame({
        "Category": ["Faculty", "Placement", "Facilities", "Fee", "Campus"],
        "Rating": ratings
    })

    st.subheader("📊 Your Rating Breakdown")
    st.bar_chart(chart_df.set_index("Category"))

    # ==============================
    # SAVE DATA
    # ==============================
    save_df = input_df.copy()
    save_df["prediction"] = prediction
    save_df["confidence"] = round(confidence, 2)

    if not os.path.exists("user_feedback.csv"):
        save_df.to_csv("user_feedback.csv", index=False)
    else:
        save_df.to_csv("user_feedback.csv", mode='a', header=False, index=False)

    st.success("✅ Your feedback has been saved!")