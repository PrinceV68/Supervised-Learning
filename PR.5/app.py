import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (BaggingClassifier, BaggingRegressor, AdaBoostClassifier,
    AdaBoostRegressor, RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor, VotingClassifier,
    StackingClassifier, StackingRegressor)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, mean_absolute_error, mean_squared_error, r2_score)
from xgboost import XGBClassifier, XGBRegressor

st.set_page_config(page_title="Smart Outcome Predictor", page_icon="🎓", layout="wide")
st.title("🎓 Smart Outcome Predictor")
st.caption("Ensemble learning dashboard | Course completion and final score prediction")
DATA_FILE = "Data/Smart_Outcome_Predictor_Dataset_5200.xlsx"


@st.cache_data
def load_data():
    return pd.read_excel(DATA_FILE)

def prepare_features(data):
    x = data.drop(columns=["student_id", "completion_status", "final_score"]).copy()
    dates = pd.to_datetime(x["course_start_date"], errors="coerce")
    x["start_month"] = dates.dt.month
    x["start_year"] = dates.dt.year
    return x.drop(columns=["course_start_date"])

@st.cache_resource(show_spinner="Training ensemble models. This may take a minute...")
def train_models(data):
    x = prepare_features(data)
    yc = data["completion_status"]
    yr = data["final_score"]
    x_train, x_test, yc_train, yc_test = train_test_split(x, yc, test_size=.2, random_state=42, stratify=yc)
    xr_train, xr_test, yr_train, yr_test = train_test_split(x, yr, test_size=.2, random_state=42)
    nums = x.select_dtypes(include="number").columns
    cats = x.select_dtypes(include="object").columns
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), nums),
        ("cat", Pipeline([("fill", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), cats)
    ])
    vote_items = [
        ("logistic", Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=1000))])),
        ("forest", Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=40, random_state=42, n_jobs=1))])),
        ("boost", Pipeline([("prep", prep), ("model", GradientBoostingClassifier(random_state=42))]))
    ]
    class_models = {
        "Decision Tree": Pipeline([("prep", prep), ("model", DecisionTreeClassifier(random_state=42))]),
        "Bagging": Pipeline([("prep", prep), ("model", BaggingClassifier(estimator=DecisionTreeClassifier(), n_estimators=30, random_state=42, n_jobs=1))]),
        "AdaBoost": Pipeline([("prep", prep), ("model", AdaBoostClassifier(n_estimators=40, random_state=42))]),
        "XGBoost": Pipeline([("prep", prep), ("model", XGBClassifier(n_estimators=70, max_depth=4, learning_rate=.05, eval_metric="logloss", random_state=42, n_jobs=1))]),
        "Hard Voting": VotingClassifier(estimators=vote_items, voting="hard"),
        "Soft Voting": VotingClassifier(estimators=vote_items, voting="soft"),
        "Stacking": StackingClassifier(estimators=vote_items, final_estimator=LogisticRegression(max_iter=1000), cv=3, n_jobs=1)
    }
    class_results, fitted_class = [], {}
    for name, model in class_models.items():
        model.fit(x_train, yc_train)
        pred = model.predict(x_test)
        proba = model.predict_proba(x_test)[:, 1] if hasattr(model, "predict_proba") else pred
        class_results.append({"Model": name, "Accuracy": accuracy_score(yc_test, pred),
            "Precision": precision_score(yc_test, pred, zero_division=0),
            "Recall": recall_score(yc_test, pred, zero_division=0),
            "F1 Score": f1_score(yc_test, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(yc_test, proba)})
        fitted_class[name] = model
    reg_models = {
        "Decision Tree": Pipeline([("prep", prep), ("model", DecisionTreeRegressor(random_state=42))]),
        "Bagging": Pipeline([("prep", prep), ("model", BaggingRegressor(estimator=DecisionTreeRegressor(), n_estimators=30, random_state=42, n_jobs=1))]),
        "AdaBoost": Pipeline([("prep", prep), ("model", AdaBoostRegressor(n_estimators=40, random_state=42))]),
        "XGBoost": Pipeline([("prep", prep), ("model", XGBRegressor(n_estimators=70, max_depth=4, learning_rate=.05, random_state=42, n_jobs=1))]),
        "Stacking": Pipeline([("prep", prep), ("model", StackingRegressor(estimators=[
            ("tree", DecisionTreeRegressor(max_depth=5, random_state=42)),
            ("forest", RandomForestRegressor(n_estimators=40, random_state=42, n_jobs=1)),
            ("boost", GradientBoostingRegressor(random_state=42))], final_estimator=Ridge(), cv=3, n_jobs=1))])
    }
    reg_results, fitted_reg = [], {}
    for name, model in reg_models.items():
        model.fit(xr_train, yr_train)
        pred = model.predict(xr_test)
        reg_results.append({"Model": name, "MAE": mean_absolute_error(yr_test, pred),
            "RMSE": mean_squared_error(yr_test, pred) ** .5, "R2 Score": r2_score(yr_test, pred)})
        fitted_reg[name] = model
    return (pd.DataFrame(class_results).sort_values("F1 Score", ascending=False),
            pd.DataFrame(reg_results).sort_values("RMSE"), fitted_class, fitted_reg, x)

try:
    data = load_data()
except Exception as error:
    st.error(f"Could not load the dataset: {error}")
    st.info("Keep the Excel dataset in the same folder as app.py.")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total students", f"{len(data):,}")
c2.metric("Dataset features", "16")
c3.metric("Completion rate", f"{data['completion_status'].mean()*100:.1f}%")
c4.metric("Average final score", f"{data['final_score'].mean():.1f}/100")

page = st.sidebar.radio("Navigation", ["Overview", "Model Evaluation", "Predict Student Outcome", "Dataset"])
if page == "Overview":
    st.subheader("Project overview")
    st.write("This application uses ensemble machine learning to estimate whether a learner completes an online course and to predict their final score.")
    a, b = st.columns(2)
    with a:
        st.markdown("#### Completion status")
        fig, ax = plt.subplots(); data["completion_status"].value_counts().sort_index().plot(kind="bar", ax=ax)
        ax.set_xticklabels(["Not completed", "Completed"], rotation=0); ax.set_ylabel("Students"); st.pyplot(fig); plt.close(fig)
    with b:
        st.markdown("#### Final score distribution")
        fig, ax = plt.subplots(); data["final_score"].plot(kind="hist", bins=20, ax=ax); ax.set_xlabel("Final score"); st.pyplot(fig); plt.close(fig)
    st.info("Use the sidebar to compare models or enter a student's learning details for a prediction.")
elif page == "Dataset":
    st.subheader("Dataset preview")
    st.write(f"Rows: {data.shape[0]} | Columns: {data.shape[1]} | Missing values: {data.isnull().sum().sum()}")
    st.dataframe(data.head(100), use_container_width=True)
    st.download_button("Download dataset CSV", data.to_csv(index=False).encode("utf-8"), "student_dataset.csv", "text/csv")
else:
    class_table, reg_table, class_models, reg_models, x_data = train_models(data)
    if page == "Model Evaluation":
        st.subheader("Classification model comparison")
        st.dataframe(class_table.style.format({c: "{:.3f}" for c in class_table.columns if c != "Model"}), use_container_width=True)
        fig, ax = plt.subplots(figsize=(9, 4)); ax.bar(class_table["Model"], class_table["F1 Score"]); ax.set_ylabel("F1 Score"); ax.tick_params(axis="x", rotation=30); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.subheader("Regression model comparison")
        st.dataframe(reg_table.style.format({c: "{:.3f}" for c in reg_table.columns if c != "Model"}), use_container_width=True)
        fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(reg_table["Model"], reg_table["RMSE"]); ax.set_ylabel("RMSE (lower is better)"); ax.tick_params(axis="x", rotation=25); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.success(f"Best classification model by F1: {class_table.iloc[0]['Model']} | Best regression model by RMSE: {reg_table.iloc[0]['Model']}")
    else:
        st.subheader("Predict a student's outcome")
        st.caption("Enter learning details below. Demographic and course fields use the values available in the dataset.")
        defaults = data.iloc[0]
        with st.form("student_form"):
            col1, col2, col3 = st.columns(3)
            with col1:
                age = st.number_input("Age", 10, 100, int(defaults.age))
                country = st.selectbox("Country / Region", sorted(data.country_region.dropna().unique()))
                device = st.selectbox("Device type", sorted(data.device_type.dropna().unique()))
                education = st.selectbox("Education background", sorted(data.education_background.dropna().unique()))
                level = st.selectbox("Course level", sorted(data.course_level.dropna().unique()))
            with col2:
                category = st.selectbox("Course category", sorted(data.course_category.dropna().unique()))
                week = st.slider("Week of year", 1, 53, int(defaults.week_of_year))
                sessions = st.number_input("Sessions", 0, 500, int(defaults.sessions))
                hours = st.number_input("Time spent (hours)", 0.0, 1000.0, float(defaults.time_spent_hours))
                videos = st.number_input("Videos watched", 0, 1000, int(defaults.videos_watched))
            with col3:
                attempts = st.number_input("Quiz attempts", 0, 500, int(defaults.quiz_attempts))
                assignments = st.number_input("Assignments submitted", 0, 500, int(defaults.assignments_submitted))
                posts = st.number_input("Forum posts", 0, 500, int(defaults.forum_posts))
                quiz = st.slider("Average quiz score", 0.0, 100.0, float(defaults.avg_quiz_score))
                attendance = st.slider("Attendance rate", 0.0, 1.0, float(defaults.attendance_rate))
            submitted = st.form_submit_button("Predict outcome", type="primary")
        if submitted:
            row = pd.DataFrame([{"age": age, "country_region": country, "device_type": device,
                "education_background": education, "course_level": level, "course_category": category,
                "week_of_year": week, "sessions": sessions, "time_spent_hours": hours,
                "videos_watched": videos, "quiz_attempts": attempts,
                "assignments_submitted": assignments, "forum_posts": posts,
                "avg_quiz_score": quiz, "attendance_rate": attendance,
                "start_month": int(pd.to_datetime(defaults.course_start_date).month),
                "start_year": int(pd.to_datetime(defaults.course_start_date).year)}])
            best_c, best_r = class_table.iloc[0]["Model"], reg_table.iloc[0]["Model"]
            outcome = class_models[best_c].predict(row)[0]
            score = reg_models[best_r].predict(row)[0]
            p1, p2 = st.columns(2)
            p1.metric("Predicted completion", "Completed" if outcome == 1 else "Not completed")
            p2.metric("Predicted final score", f"{np.clip(score, 0, 100):.1f} / 100")
            st.caption(f"Models selected using held-out test results: {best_c} and {best_r}. Predictions are estimates, not guarantees.")
