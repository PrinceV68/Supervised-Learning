import gzip
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Page configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Robust Regression Engine | House Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #0b1020; color: #edf2ff; }
      [data-testid="stHeader"] { background: rgba(11,16,32,.88); }
      [data-testid="stSidebar"] { background: #10182b; border-right: 1px solid #26324a; }
      h1, h2, h3 { font-family: 'Space Grotesk', sans-serif !important; }
      .hero { padding: 28px 30px; border: 1px solid #293754; border-radius: 20px;
              background: linear-gradient(125deg,#172642 0%,#111a30 55%,#142b3a 100%);
              margin-bottom: 24px; }
      .eyebrow { color: #62d8d0; text-transform: uppercase; letter-spacing: 2px;
                 font-size: 11px; font-weight: 700; }
      .hero h1 { font-size: clamp(27px,4vw,42px); margin: 8px 0 5px; color: #f5f8ff; }
      .hero p { color: #aab8d0; margin: 0; font-size: 14px; }
      .section-card { background: #111a2d; border: 1px solid #273550; border-radius: 16px;
                      padding: 20px 22px; margin-bottom: 16px; }
      .section-title { color: #eaf0ff; font-family: 'Space Grotesk',sans-serif;
                       font-size: 18px; font-weight: 600; margin-bottom: 4px; }
      .section-sub { color: #8fa0bd; font-size: 12px; margin-bottom: 15px; }
      .prediction-card { background: linear-gradient(135deg,#123b42,#142b3c);
                         border: 1px solid #28616a; border-radius: 18px; padding: 24px; }
      .prediction-label { color: #9bded9; font-size: 12px; text-transform: uppercase;
                          letter-spacing: 1.5px; font-weight: 700; }
      .prediction-value { color: #ffffff; font-family: 'Space Grotesk',sans-serif;
                          font-size: clamp(28px,4vw,42px); font-weight: 700; margin: 8px 0; }
      .muted { color: #91a1bc; font-size: 12px; }
      div.stButton > button[kind="primary"] { background: #35c8bd; color: #071a20;
          border: 0; border-radius: 10px; font-weight: 700; min-height: 48px; }
      div.stButton > button[kind="primary"]:hover { background: #65ded4; color: #071a20; }
      div[data-testid="stMetric"] { background: #111a2d; border: 1px solid #273550;
          padding: 15px; border-radius: 13px; }
      div[data-testid="stMetricLabel"] { color: #9aabc6; }
      div[data-testid="stMetricValue"] { color: #f2f6ff; }
      .footer { text-align:center; color:#71819d; font-size:11px; padding:24px 0 8px; }
      label, .stMarkdown p { color: #d5def0; }
      [data-baseweb="input"], [data-baseweb="select"] { background-color: #17233a; }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "house_price_model.pkl.gz"
FEATURES = [
    "area_sqft", "bedrooms", "bathrooms", "location_score", "property_age",
    "distance_city_km", "near_school", "near_metro", "crime_rate_index",
    "year", "month",
]


def load_model():
    if not MODEL_PATH.exists():
        st.error("Compressed model file not found. Keep house_price_model.pkl.gz in the same folder as app.py.")
        st.stop()
    try:
        # Only load a trusted model file created by this project.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with gzip.open(MODEL_PATH, "rb") as file:
                model = pickle.load(file)
        expected = getattr(model, "n_features_in_", None)
        if expected is not None and expected != len(FEATURES):
            st.error(f"Model expects {expected} features, but this app supplies {len(FEATURES)}.")
            st.stop()
        return model
    except Exception as exc:
        st.error(f"Could not load the trained model: {exc}")
        st.stop()


@st.cache_resource
def get_model():
    return load_model()


def format_inr(value: float) -> str:
    """Format a number using Indian digit grouping."""
    value = int(round(float(value)))
    sign = "-" if value < 0 else ""
    digits = str(abs(value))
    if len(digits) <= 3:
        return f"{sign}₹{digits}"
    last_three = digits[-3:]
    remaining = digits[:-3]
    groups = []
    while remaining:
        groups.insert(0, remaining[-2:])
        remaining = remaining[:-2]
    return f"{sign}₹{','.join(groups)},{last_three}"


model = get_model()

# -----------------------------------------------------------------------------
# Sidebar
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🏠 Robust Regression Engine")
    st.caption("House Price Prediction")
    st.markdown("---")
    st.markdown("**About this application**")
    st.write("Enter property characteristics to estimate its price using the trained Random Forest Regression model.")
    st.markdown("---")
    st.markdown("**Model information**")
    st.write("Algorithm: Random Forest Regressor")
    st.write(f"Input features: {len(FEATURES)}")
    st.write("Target: House price (INR)")
    st.markdown("---")
    st.caption("Prediction is an estimate based on the patterns learned from the project dataset.")

# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Machine Learning · Regression</div>
      <h1>House Price Predictor</h1>
      <p>Explore a property profile and generate an estimated market price with your trained model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("### Property details")
st.caption("Fill in the property information below. The values are prefilled with typical dataset values as a starting point.")

with st.form("property_prediction_form", border=False):
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="section-title">🏡 Property specifications</div>', unsafe_allow_html=True)
        area = st.number_input("Area (square feet)", min_value=100, max_value=10000, value=1700, step=50)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=15, value=3, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=15, value=3, step=1)
        property_age = st.number_input("Property age (years)", min_value=0, max_value=150, value=20, step=1)
        sale_date = st.date_input("Sale date", value=pd.Timestamp("2023-06-01").date(), min_value=pd.Timestamp("1990-01-01").date(), max_value=pd.Timestamp("2050-12-31").date())

    with right:
        st.markdown('<div class="section-title">📍 Location & surroundings</div>', unsafe_allow_html=True)
        location_score = st.slider("Location score", min_value=1.0, max_value=10.0, value=6.5, step=0.1)
        distance_city = st.number_input("Distance from city (km)", min_value=0.0, max_value=100.0, value=13.0, step=0.5)
        crime_rate = st.number_input("Crime rate index", min_value=0.0, max_value=20.0, value=4.2, step=0.1)
        near_school = st.selectbox("School nearby?", options=[("Yes", 1), ("No", 0)], format_func=lambda x: x[0])[1]
        near_metro = st.selectbox("Metro nearby?", options=[("Yes", 1), ("No", 0)], format_func=lambda x: x[0])[1]

    st.markdown("---")
    submitted = st.form_submit_button("Predict House Price", type="primary", use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        "area_sqft": area,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "location_score": location_score,
        "property_age": property_age,
        "distance_city_km": distance_city,
        "near_school": near_school,
        "near_metro": near_metro,
        "crime_rate_index": crime_rate,
        "year": sale_date.year,
        "month": sale_date.month,
    }], columns=FEATURES)

    try:
        prediction = float(model.predict(input_data)[0])
        if not np.isfinite(prediction):
            raise ValueError("The model returned an invalid prediction.")
        st.markdown("---")
        st.markdown("### Prediction result")
        result_col, details_col = st.columns([1.15, 1], gap="large")
        with result_col:
            st.markdown(
                f'''<div class="prediction-card">
                    <div class="prediction-label">Estimated house price</div>
                    <div class="prediction-value">{format_inr(prediction)}</div>
                    <div class="muted">Random Forest model · Prediction in Indian Rupees</div>
                </div>''',
                unsafe_allow_html=True,
            )
        with details_col:
            st.markdown("**Prediction overview**")
            st.metric("Price in lakhs", f"₹{prediction / 100000:.2f} lakh")
            st.metric("Price per sq. ft.", format_inr(prediction / area))
            st.metric("Property area", f"{area:,} sq. ft.")

        with st.expander("View submitted property data"):
            display_data = input_data.copy()
            display_data["near_school"] = display_data["near_school"].map({1: "Yes", 0: "No"})
            display_data["near_metro"] = display_data["near_metro"].map({1: "Yes", 0: "No"})
            st.dataframe(display_data, use_container_width=True, hide_index=True)

        st.info("This is a machine-learning estimate, not an official property valuation or guaranteed sale price.")
    except Exception as exc:
        st.error(f"Prediction could not be generated: {exc}")
else:
    st.markdown(
        '<div class="section-card"><div class="section-title">Ready to estimate?</div>'
        '<div class="section-sub">Complete the property details and select Predict House Price to see the model output here.</div></div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="footer">ROBUST REGRESSION ENGINE · HOUSE PRICE PREDICTION</div>', unsafe_allow_html=True)
