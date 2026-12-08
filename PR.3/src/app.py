import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import roc_curve, roc_auc_score

from risk_model import run_analysis

st.set_page_config(
    page_title="Credit Risk Dashboard",
    page_icon="📊",
    layout="wide"
)

# Page styling
st.markdown("""
<style>
    .block-container {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .main-title {
        font-size: 2rem;
        font-weight: 750;
        margin-bottom: 0.15rem;
    }
    .sub-title {
        color: #8b95a7;
        font-size: 0.95rem;
        margin-bottom: 1.4rem;
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin-top: 1.2rem;
        margin-bottom: 0.6rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        padding: 14px 16px;
        border-radius: 12px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.65rem;
    }
    .info-panel {
        background: rgba(128, 128, 128, 0.08);
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 12px;
    }
    .small-note {
        color: #8b95a7;
        font-size: 0.82rem;
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-title">Customer Credit Risk</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Machine learning dashboard · Risk classification and model evaluation</div>',
    unsafe_allow_html=True
)

with st.sidebar:
    st.header("Project controls")
    st.write("The project dataset loads automatically. You can also upload another CSV.")
    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"],
        help="Optional: upload another CSV. If empty, the included data/credit_risk.csv is used."
    )
    iterations = st.slider("Randomized Search iterations", 2, 6, 3)
    run_button = st.button("Run model analysis", type="primary", use_container_width=True)
    st.divider()
    st.caption("Target column: risk_status")
    st.caption("0 = Low Risk · 1 = High Risk")

# Load the included dataset by default; an uploaded CSV takes priority.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = PROJECT_ROOT / "data" / "credit_risk.csv"

try:
    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)
    elif DEFAULT_DATASET.exists():
        data = pd.read_csv(DEFAULT_DATASET)
    else:
        st.error("Dataset not found. Add data/credit_risk.csv or upload a CSV from the sidebar.")
        st.stop()
except Exception as error:
    st.error(f"Could not read the dataset: {error}")
    st.stop()

if "risk_status" not in data.columns:
    st.error("The uploaded CSV must contain a `risk_status` column.")
    st.stop()

# Dataset overview
st.markdown('<div class="section-title">Dataset overview</div>', unsafe_allow_html=True)
total_rows = len(data)
missing_values = int(data.isna().sum().sum())
risk_counts = data["risk_status"].value_counts()

m1, m2, m3 = st.columns(3)
m1.metric("Total customers", f"{total_rows:,}")
m2.metric("Dataset columns", f"{len(data.columns):,}")
m3.metric("Missing values", f"{missing_values:,}")

with st.expander("Preview dataset"):
    st.dataframe(data.head(10), use_container_width=True)

with st.expander("Risk category distribution"):
    count_col, chart_col = st.columns([1, 2])
    with count_col:
        st.write("**Class counts**")
        st.write(risk_counts.rename(index={0: "Low Risk", 1: "High Risk"}))
    with chart_col:
        st.bar_chart(risk_counts.sort_index())

# Train only after the user clicks the button
if run_button:
    with st.spinner("Training and evaluating models. Please wait..."):
        try:
            st.session_state["risk_output"] = run_analysis(
                data,
                random_search_iterations=iterations
            )
        except Exception as error:
            st.error(f"Model analysis could not be completed: {error}")
            st.stop()

if "risk_output" not in st.session_state:
    st.info("Click **Run model analysis** in the sidebar when you are ready.")
    st.stop()

output = st.session_state["risk_output"]
results = output["results"]

st.divider()
st.markdown('<div class="section-title">Model performance</div>', unsafe_allow_html=True)
st.dataframe(
    results.style.format({
        "Accuracy": "{:.3f}",
        "Precision": "{:.3f}",
        "Recall": "{:.3f}",
        "F1-Score": "{:.3f}",
        "AUC-ROC": "{:.3f}"
    }),
    use_container_width=True
)

st.download_button(
    "Download evaluation table",
    results.to_csv(index=False).encode("utf-8"),
    file_name="model_evaluation.csv",
    mime="text/csv"
)

# Confusion matrix and error counts
st.markdown('<div class="section-title">Selected model</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="info-panel"><b>{output["best_name"]}</b><br>'
    '<span class="small-note">Selected by recall first, then F1-score and AUC-ROC. '
    'Review false positives as well before making a final decision.</span></div>',
    unsafe_allow_html=True
)

cm = output["best_confusion_matrix"]
tn, fp, fn, tp = cm.ravel()

a, b, c, d = st.columns(4)
a.metric("True negatives", f"{int(tn):,}")
b.metric("False positives", f"{int(fp):,}")
c.metric("False negatives", f"{int(fn):,}")
d.metric("True positives", f"{int(tp):,}")

left, right = st.columns([1, 1])
with left:
    st.markdown("**Confusion matrix**")
    confusion_df = pd.DataFrame(
        cm,
        index=["Actual Low Risk", "Actual High Risk"],
        columns=["Predicted Low Risk", "Predicted High Risk"]
    )
    st.dataframe(confusion_df, use_container_width=True)

with right:
    st.markdown("**Error interpretation**")
    st.write(
        f"- **False negatives ({int(fn)}):** high-risk customers classified as low risk."
    )
    st.write(
        f"- **False positives ({int(fp)}):** low-risk customers classified as high risk."
    )

# Compact ROC chart
st.divider()
st.markdown('<div class="section-title">ROC curve comparison</div>', unsafe_allow_html=True)
st.caption("A curve closer to the top-left corner generally indicates better class separation.")

fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=100)
for name, model in output["models"].items():
    probabilities = model.predict_proba(output["X_test_ready"])[:, 1]
    fpr, tpr, _ = roc_curve(output["y_test"], probabilities)
    auc_value = roc_auc_score(output["y_test"], probabilities)
    ax.plot(fpr, tpr, linewidth=1.8, label=f"{name} ({auc_value:.3f})")

ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="gray", label="Random")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1.02)
ax.set_xlabel("False Positive Rate", fontsize=9)
ax.set_ylabel("True Positive Rate", fontsize=9)
ax.set_title("ROC Curve", fontsize=12, pad=10)
ax.tick_params(labelsize=8)
ax.grid(alpha=0.2)
ax.legend(loc="lower right", fontsize=7, frameon=False)
fig.tight_layout()

chart_col, empty_col = st.columns([1, 1])
with chart_col:
    st.pyplot(fig, use_container_width=False)
plt.close(fig)

# Overfitting check
st.markdown('<div class="section-title">Training vs testing accuracy</div>', unsafe_allow_html=True)
overfit_table = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest"],
    "Training accuracy": [
        output["tree_train_accuracy"],
        output["forest_train_accuracy"]
    ],
    "Testing accuracy": [
        output["tree_test_accuracy"],
        output["forest_test_accuracy"]
    ]
})
st.dataframe(
    overfit_table.style.format({
        "Training accuracy": "{:.3f}",
        "Testing accuracy": "{:.3f}"
    }),
    use_container_width=True
)

# Tuning details
with st.expander("View hyperparameter tuning details"):
    st.write("**Decision Tree:**", output["dt_search"].best_params_)
    st.write("**Random Forest:**", output["rf_search"].best_params_)
    st.write("**Selected model family:**", output["selected_family"])
    st.write("**Grid Search parameters:**", output["grid_search"].best_params_)

st.caption("Academic project dashboard · Results depend on the uploaded dataset and model run.")