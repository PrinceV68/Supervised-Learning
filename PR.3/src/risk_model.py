import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split, RandomizedSearchCV, GridSearchCV, StratifiedKFold
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    roc_curve, make_scorer
)

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN


def prepare_data(data):
    data = data.copy()

    if "risk_status" not in data.columns:
        raise ValueError("The dataset must contain a risk_status column.")

    data = data.dropna(subset=["risk_status"])
    data["risk_status"] = pd.to_numeric(data["risk_status"], errors="coerce")
    data = data.dropna(subset=["risk_status"])
    data["risk_status"] = data["risk_status"].astype(int)

    if not set(data["risk_status"].unique()).issubset({0, 1}):
        raise ValueError("risk_status must contain only 0 and 1.")

    if "last_transaction_date" in data.columns:
        dates = pd.to_datetime(data["last_transaction_date"], errors="coerce")
        data["transaction_year"] = dates.dt.year
        data["transaction_month"] = dates.dt.month
        data["transaction_day"] = dates.dt.day
        data = data.drop(columns=["last_transaction_date"])

    drop_columns = ["risk_status"]
    if "customer_id" in data.columns:
        drop_columns.append("customer_id")

    X = data.drop(columns=drop_columns)
    y = data["risk_status"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_columns = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = X_train.select_dtypes(exclude=np.number).columns.tolist()

    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("imputer", KNNImputer(n_neighbors=5))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_ready": X_train_ready,
        "X_test_ready": X_test_ready,
        "preprocessor": preprocessor,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "feature_names": X.columns.tolist()
    }


def get_scores(model, X_test, y_test):
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    return {
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, zero_division=0),
        "Recall": recall_score(y_test, predictions, zero_division=0),
        "F1-Score": f1_score(y_test, predictions, zero_division=0),
        "AUC-ROC": roc_auc_score(y_test, probabilities)
    }


def run_analysis(data, random_search_iterations=3):
    prepared = prepare_data(data)
    X_train = prepared["X_train_ready"]
    X_test = prepared["X_test_ready"]
    y_train = prepared["y_train"]
    y_test = prepared["y_test"]

    models = {}
    rows = []

    # Baseline Logistic Regression
    baseline = LogisticRegression(max_iter=1000, random_state=42)
    baseline.fit(X_train, y_train)
    models["Logistic Regression"] = baseline

    # Resampling methods are applied only to the training set.
    samplers = {
        "Under-Sampling": RandomUnderSampler(random_state=42),
        "Over-Sampling": RandomOverSampler(random_state=42),
        "SMOTE": SMOTE(random_state=42),
        "ADASYN": ADASYN(random_state=42)
    }

    for name, sampler in samplers.items():
        try:
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
            model = LogisticRegression(max_iter=1000, random_state=42)
            model.fit(X_resampled, y_resampled)
            models[name] = model
        except Exception as error:
            print(f"{name} could not be trained: {error}")

    # Tree-based models
    decision_tree = DecisionTreeClassifier(random_state=42)
    decision_tree.fit(X_train, y_train)
    models["Decision Tree"] = decision_tree

    random_forest = RandomForestClassifier(
        n_estimators=150, random_state=42, n_jobs=1
    )
    random_forest.fit(X_train, y_train)
    models["Random Forest"] = random_forest

    # Training and testing scores are used to check overfitting.
    tree_train_accuracy = accuracy_score(y_train, decision_tree.predict(X_train))
    tree_test_accuracy = accuracy_score(y_test, decision_tree.predict(X_test))
    forest_train_accuracy = accuracy_score(y_train, random_forest.predict(X_train))
    forest_test_accuracy = accuracy_score(y_test, random_forest.predict(X_test))

    # Randomized Search for Decision Tree and Random Forest
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    recall_scorer = make_scorer(recall_score, zero_division=0)

    dt_parameters = {
        "max_depth": [None, 3, 5, 8, 12, 16, 20],
        "min_samples_split": [2, 5, 10, 15, 20],
        "min_samples_leaf": [1, 2, 4, 6, 8],
        "criterion": ["gini", "entropy"]
    }

    rf_parameters = {
        "n_estimators": [50, 75, 100],
        "max_depth": [None, 8],
        "min_samples_split": [2, 5],
        "min_samples_leaf": [1, 2],
        "max_features": ["sqrt", "log2"]
    }

    dt_search = RandomizedSearchCV(
        DecisionTreeClassifier(random_state=42),
        dt_parameters,
        n_iter=random_search_iterations,
        scoring=recall_scorer,
        cv=cv,
        random_state=42,
        n_jobs=1
    )
    dt_search.fit(X_train, y_train)

    rf_search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=1),
        rf_parameters,
        n_iter=random_search_iterations,
        scoring=recall_scorer,
        cv=cv,
        random_state=42,
        n_jobs=1
    )
    rf_search.fit(X_train, y_train)

    models["Tuned Decision Tree"] = dt_search.best_estimator_
    models["Tuned Random Forest"] = rf_search.best_estimator_

    # Fine-tune the family that achieved the better cross-validation recall.
    if rf_search.best_score_ >= dt_search.best_score_:
        selected_family = "Random Forest"
        grid_base = RandomForestClassifier(random_state=42, n_jobs=1)
        grid_parameters = {
            "n_estimators": [50, 75],
            "max_depth": [None, 8],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2]
        }
    else:
        selected_family = "Decision Tree"
        grid_base = DecisionTreeClassifier(random_state=42)
        grid_parameters = {
            "max_depth": [None, 5, 8, 12, 16],
            "min_samples_split": [2, 5],
            "min_samples_leaf": [1, 2],
            "criterion": ["gini", "entropy"]
        }

    grid_search = GridSearchCV(
        grid_base,
        grid_parameters,
        scoring=recall_scorer,
        cv=cv,
        n_jobs=1
    )
    grid_search.fit(X_train, y_train)
    models["Grid Search Best Model"] = grid_search.best_estimator_

    for name, model in models.items():
        scores = get_scores(model, X_test, y_test)
        rows.append({"Model": name, **scores})

    results = pd.DataFrame(rows).sort_values(
        by=["Recall", "F1-Score", "AUC-ROC"],
        ascending=False
    ).reset_index(drop=True)

    best_name = results.iloc[0]["Model"]
    best_model = models[best_name]
    best_predictions = best_model.predict(X_test)
    best_probabilities = best_model.predict_proba(X_test)[:, 1]
    best_cm = confusion_matrix(y_test, best_predictions)
    fpr, tpr, thresholds = roc_curve(y_test, best_probabilities)

    return {
        **prepared,
        "models": models,
        "results": results,
        "best_name": best_name,
        "best_model": best_model,
        "best_predictions": best_predictions,
        "best_probabilities": best_probabilities,
        "best_confusion_matrix": best_cm,
        "roc_curve": (fpr, tpr, thresholds),
        "tree_train_accuracy": tree_train_accuracy,
        "tree_test_accuracy": tree_test_accuracy,
        "forest_train_accuracy": forest_train_accuracy,
        "forest_test_accuracy": forest_test_accuracy,
        "dt_search": dt_search,
        "rf_search": rf_search,
        "grid_search": grid_search,
        "selected_family": selected_family
    }
