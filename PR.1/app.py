from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="House Price Prediction | PR.1",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = [
    "area_sqft",
    "bedrooms",
    "bathrooms",
    "location_score",
    "age_years",
    "distance_city_km",
    "lot_size_sqft",
    "has_garage",
    "has_pool",
    "renovation_years_ago",
]
TARGET = "house_price_inr"
DATASET_NAME = "RealEstate_HousePrice_Dataset_4200.xlsx"


# ---------------------------------------------------------
# Styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b1220 0%, #111827 55%, #101a2d 100%);
        color: #e5e7eb;
    }
    [data-testid="stSidebar"] {
        background: #0b1220;
        border-right: 1px solid rgba(148, 163, 184, .18);
    }
    [data-testid="stMetric"] {
        background: rgba(30, 41, 59, .72);
        border: 1px solid rgba(148, 163, 184, .18);
        padding: 16px;
        border-radius: 14px;
    }
    div[data-testid="stForm"] {
        background: rgba(30, 41, 59, .55);
        border: 1px solid rgba(148, 163, 184, .18);
        padding: 20px;
        border-radius: 16px;
    }
    .hero {
        padding: 26px 28px;
        border-radius: 18px;
        background: linear-gradient(115deg, rgba(30, 64, 175, .35), rgba(14, 116, 144, .18));
        border: 1px solid rgba(96, 165, 250, .25);
        margin-bottom: 22px;
    }
    .hero p { color: #cbd5e1; margin-bottom: 0; }
    .muted { color: #94a3b8; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------
@st.cache_data
def load_dataset(uploaded_file=None):
    if uploaded_file is not None:
        frame = pd.read_excel(uploaded_file)
    else:
        base_dir = Path(__file__).resolve().parent
        possible_paths = [
            base_dir / "Dataset" / DATASET_NAME,
            base_dir / DATASET_NAME,
            base_dir.parent / "Dataset" / DATASET_NAME,
        ]
        dataset_path = next((path for path in possible_paths if path.exists()), None)
        if dataset_path is None:
            raise FileNotFoundError(
                f"Could not find {DATASET_NAME}. Put it in a 'Dataset' folder "
                "next to app.py, or upload it from the sidebar."
            )
        frame = pd.read_excel(dataset_path)

    missing_columns = [col for col in FEATURES + [TARGET] if col not in frame.columns]
    if missing_columns:
        raise ValueError("Dataset is missing required columns: " + ", ".join(missing_columns))

    frame = frame[FEATURES + [TARGET]].dropna().copy()
    return frame


@st.cache_resource
def load_trained_models():
    base_dir = Path(__file__).resolve().parent
    model_path = base_dir / "house_price_models_pr1.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            "house_price_models_pr1.pkl was not found. "
            "Place it in the same folder as app.py."
        )

    with model_path.open("rb") as model_file:
        bundle = pickle.load(model_file)

    return bundle


# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <h1>House Price Prediction</h1>
        <p>PR.1 · Regression models · Real estate price estimation</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("Project Menu")
    page = st.radio(
        "Navigate",
        ["Prediction", "Model Comparison", "Dataset Overview", "About"],
    )
    st.divider()
    st.caption("Dataset: RealEstate House Price · 4,200 records")
    uploaded_dataset = st.file_uploader(
        "Upload dataset (optional)",
        type=["xlsx", "xls"],
        help="Use this if the Excel dataset is not stored in the project's Dataset folder.",
    )

try:
    data = load_dataset(uploaded_dataset)
    model_bundle = load_trained_models()
    models = {
        name: (item["model"], item["features"])
        for name, item in model_bundle["models"].items()
    }
    comparison = model_bundle["comparison"]
    X_train_count = int(model_bundle["dataset_rows"] * (1 - model_bundle["test_size"]))
    X_test_count = model_bundle["dataset_rows"] - X_train_count
except Exception as exc:
    st.error(f"Unable to start the application: {exc}")
    st.info(
        "Expected project structure: app.py and a Dataset folder containing "
        f"{DATASET_NAME}."
    )
    st.stop()


# ---------------------------------------------------------
# Prediction page
# ---------------------------------------------------------
if page == "Prediction":
    st.subheader("Estimate a property's market price")
    st.write("Enter the house details below and select a regression model.")

    left, right = st.columns([1.2, 0.8], gap="large")

    with left:
        with st.form("prediction_form"):
            st.markdown("#### Property details")
            c1, c2 = st.columns(2)

            with c1:
                area = st.number_input("Area (sq ft)", min_value=100, max_value=20000,
                                       value=1800, step=50)
                bedrooms = st.number_input("Bedrooms", min_value=1, max_value=20, value=3)
                bathrooms = st.number_input("Bathrooms", min_value=1, max_value=15, value=2)
                location_score = st.slider("Location score", 0.0, 10.0, 7.0, 0.1)
                age_years = st.number_input("Property age (years)", min_value=0,
                                            max_value=200, value=10)

            with c2:
                distance = st.number_input("Distance from city (km)", min_value=0.0,
                                            max_value=200.0, value=10.0, step=0.5)
                lot_size = st.number_input("Lot size (sq ft)", min_value=100,
                                           max_value=100000, value=4000, step=100)
                garage = st.selectbox("Has garage?", ["Yes", "No"])
                pool = st.selectbox("Has swimming pool?", ["Yes", "No"])
                renovation = st.number_input("Years since renovation", min_value=0,
                                              max_value=200, value=5)

            selected_model = st.selectbox(
                "Prediction model",
                list(models.keys()),
                index=1,
                help="Multiple Linear uses all ten house features. Simple and Polynomial models use area only.",
            )
            submitted = st.form_submit_button(
                "Predict House Price",
                type="primary",
                use_container_width=True,
            )

    with right:
        st.markdown("#### Model snapshot")
        best_row = comparison.sort_values("RMSE").iloc[0]
        st.metric("Lowest test RMSE", f"₹{best_row['RMSE']:,.0f}")
        st.metric("Best model by RMSE", best_row["Model"])
        st.metric("Training records", f"{X_train_count:,}")
        st.metric("Testing records", f"{X_test_count:,}")
        st.caption("Models are trained from the included dataset when the app starts.")

    if submitted:
        input_values = {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "location_score": location_score,
            "age_years": age_years,
            "distance_city_km": distance,
            "lot_size_sqft": lot_size,
            "has_garage": 1 if garage == "Yes" else 0,
            "has_pool": 1 if pool == "Yes" else 0,
            "renovation_years_ago": renovation,
        }
        model, used_features = models[selected_model]
        input_frame = pd.DataFrame(
            [[input_values[column] for column in used_features]],
            columns=used_features,
        )
        prediction = float(model.predict(input_frame)[0])

        st.divider()
        st.success("Prediction completed")
        st.markdown("### Estimated house price")
        st.markdown(
            f"<h1 style='color:#38bdf8; font-size:2.7rem;'>₹{prediction:,.0f}</h1>",
            unsafe_allow_html=True,
        )
        st.caption(f"Model used: {selected_model}")
        st.write("**Submitted property details**")
        display_values = {
            "Area": f"{area:,} sq ft",
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Location score": location_score,
            "Property age": f"{age_years} years",
            "Distance from city": f"{distance} km",
            "Lot size": f"{lot_size:,} sq ft",
            "Garage": garage,
            "Swimming pool": pool,
            "Years since renovation": renovation,
        }
        st.dataframe(
            pd.DataFrame(display_values.items(), columns=["Feature", "Value"]),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "This is an estimate from a trained regression model, not a property valuation or guarantee."
        )


# ---------------------------------------------------------
# Model comparison page
# ---------------------------------------------------------
elif page == "Model Comparison":
    st.subheader("Regression model comparison")
    st.write("All scores below are calculated on the same 20% test split (random_state=42).")

    best = comparison.sort_values("RMSE").iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Best model", best["Model"])
    m2.metric("Lowest RMSE", f"₹{best['RMSE']:,.0f}")
    m3.metric("Best model R²", f"{best['R²']:.4f}")

    st.dataframe(
        comparison.sort_values("RMSE").style.format(
            {"MAE": "₹{:,.0f}", "RMSE": "₹{:,.0f}", "R²": "{:.4f}",
             "Train RMSE": "₹{:,.0f}", "Test RMSE": "₹{:,.0f}"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Test RMSE by model")
    chart_data = comparison.set_index("Model")[["RMSE"]]
    st.bar_chart(chart_data)

    st.markdown("#### Train vs test RMSE")
    error_data = comparison.set_index("Model")[["Train RMSE", "Test RMSE"]]
    st.bar_chart(error_data)

    st.info(
        "A lower RMSE means lower typical prediction error. R² indicates the proportion "
        "of target variation explained by the model. A gap between training and test RMSE "
        "can be a sign of overfitting."
    )


# ---------------------------------------------------------
# Dataset overview page
# ---------------------------------------------------------
elif page == "Dataset Overview":
    st.subheader("Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Records", f"{len(data):,}")
    b.metric("Input features", len(FEATURES))
    c.metric("Missing values", int(data.isna().sum().sum()))

    st.markdown("#### Preview")
    st.dataframe(data.head(20), use_container_width=True, hide_index=True)

    st.markdown("#### House price distribution")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(data[TARGET], bins=30)
    ax.set_xlabel("House price (INR)")
    ax.set_ylabel("Number of houses")
    ax.set_title("Distribution of house prices")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Area and house price")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.scatter(data["area_sqft"], data[TARGET], alpha=0.45)
    ax.set_xlabel("Area (sq ft)")
    ax.set_ylabel("House price (INR)")
    ax.set_title("Area vs house price")
    ax.grid(alpha=0.2)
    st.pyplot(fig)
    plt.close(fig)


# ---------------------------------------------------------
# About page
# ---------------------------------------------------------
else:
    st.subheader("About this project")
    st.write(
        "This Streamlit app is based on the PR.1 House Price Prediction notebook. "
        "It uses the RealEstate_HousePrice_Dataset_4200.xlsx dataset and compares "
        "Simple Linear Regression, Multiple Linear Regression, Polynomial Regression "
        "(degree 2), and Polynomial Regression (degree 3)."
    )
    st.markdown("#### Features used")
    st.write(", ".join(FEATURES))
    st.markdown("#### Target column")
    st.code(TARGET)
    st.markdown("#### Train-test split")
    st.write("80% training data and 20% testing data, with random_state=42. Models are loaded from the included pickle file.")
    st.caption("PR.1 · Supervised Learning · Regression")
