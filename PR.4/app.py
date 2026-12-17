import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Message Intelligence System",
    page_icon="",
    layout="wide"
)

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "message_intelligence_model.joblib"
FEATURE_PATH = ROOT / "models" / "feature_columns.json"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def load_features():
    with open(FEATURE_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


st.title("Message Intelligence System")
st.write("Classify a message as spam or legitimate using the trained machine learning model.")

with st.sidebar:
    st.header("Project information")
    st.write("Model: Support Vector Machine (RBF kernel)")
    st.write("Class 0: Legitimate")
    st.write("Class 1: Spam")
    st.caption("This is an educational project. Its predictions should not be treated as guaranteed results.")

if not MODEL_PATH.exists() or not FEATURE_PATH.exists():
    st.error("Required model files are missing. Keep the models folder beside app.py.")
    st.stop()

FEATURES = load_features()

st.subheader("Enter message details")
st.caption(
    "This version uses the numerical features prepared in the project dataset. "
    "It does not classify raw message text directly."
)

defaults = {
    "message_length": 80,
    "word_count": 14,
    "num_urls": 0,
    "num_digits": 0,
    "num_special_chars": 0,
    "spam_keyword_score": 0,
    "legit_keyword_score": 1,
    "sender_activity_score": 40.0,
    "sender_account_age_days": 250.0,
    "messages_sent_last_24h": 5.0,
    "hour_of_day": 12,
    "day_of_week": 2,
}

with st.form("message_details"):
    first, second, third = st.columns(3)
    values = {}

    with first:
        values["message_length"] = st.number_input(
            "Message length", min_value=0, max_value=10000,
            value=defaults["message_length"]
        )
        values["word_count"] = st.number_input(
            "Word count", min_value=0, max_value=3000,
            value=defaults["word_count"]
        )
        values["num_urls"] = st.number_input(
            "Number of URLs", min_value=0, max_value=100,
            value=defaults["num_urls"]
        )
        values["num_digits"] = st.number_input(
            "Number of digits", min_value=0, max_value=1000,
            value=defaults["num_digits"]
        )

    with second:
        values["num_special_chars"] = st.number_input(
            "Special characters", min_value=0, max_value=1000,
            value=defaults["num_special_chars"]
        )
        values["spam_keyword_score"] = st.number_input(
            "Spam keyword score", min_value=0, max_value=100,
            value=defaults["spam_keyword_score"]
        )
        values["legit_keyword_score"] = st.number_input(
            "Legitimate keyword score", min_value=0, max_value=100,
            value=defaults["legit_keyword_score"]
        )
        values["sender_activity_score"] = st.number_input(
            "Sender activity score", min_value=0.0, max_value=100.0,
            value=defaults["sender_activity_score"]
        )

    with third:
        values["sender_account_age_days"] = st.number_input(
            "Sender account age (days)", min_value=0.0, max_value=10000.0,
            value=defaults["sender_account_age_days"]
        )
        values["messages_sent_last_24h"] = st.number_input(
            "Messages sent in last 24 hours", min_value=0.0, max_value=100000.0,
            value=defaults["messages_sent_last_24h"]
        )
        values["hour_of_day"] = st.slider(
            "Hour of day", min_value=0, max_value=23,
            value=defaults["hour_of_day"]
        )
        values["day_of_week"] = st.selectbox(
            "Day of week (Monday = 0)", options=list(range(7)),
            index=defaults["day_of_week"]
        )

    submitted = st.form_submit_button("Analyze message", type="primary")

if submitted:
    try:
        input_data = pd.DataFrame(
            [[values[name] for name in FEATURES]],
            columns=FEATURES
        )
        trained_model = load_model()
        prediction = int(trained_model.predict(input_data)[0])
        spam_probability = float(trained_model.predict_proba(input_data)[0][1])

        st.divider()
        left, right = st.columns(2)

        with left:
            if prediction == 1:
                st.error("Prediction: SPAM MESSAGE")
            else:
                st.success("Prediction: LEGITIMATE MESSAGE")

        with right:
            st.metric("Estimated spam probability", f"{spam_probability:.1%}")
            st.progress(spam_probability)

        st.caption("The probability is an estimate from the trained model, not a guarantee.")
    except Exception as error:
        st.error(f"Could not analyze the entered details: {error}")
