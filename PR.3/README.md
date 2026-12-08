 <div align="center">

# Customer Credit Risk Analysis

### Machine Learning · Classification · Risk Prediction

[![Typing SVG](https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&pause=1000&color=22D3EE&center=true&vCenter=true&width=650&lines=Customer+Credit+Risk+Classification;Exploratory+Data+Analysis;Imbalanced+Data+Handling;Machine+Learning+Model+Evaluation)](https://git.io/typing-svg)

**A machine learning project for identifying customer credit risk using classification algorithms, data preprocessing and model evaluation.**

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

</div>

---

## Table of Contents

- [About the Project](#about-the-project)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Project Scope](#project-scope)
- [Dataset Information](#dataset-information)
- [Methodology](#methodology)
- [Algorithms and Techniques](#algorithms-and-techniques)
- [Evaluation Metrics](#evaluation-metrics)
- [Technologies Used](#technologies-used)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Project](#running-the-project)
- [Streamlit Dashboard](#streamlit-dashboard)
- [Results and Performance](#results-and-performance)
- [Project Visualizations](#project-visualizations)
- [Future Improvements](#future-improvements)
- [Limitations](#limitations)
- [Author](#author)
- [License](#license)

---

## About the Project

**Customer Credit Risk Analysis** is a machine learning project that uses customer-related information to classify accounts into two risk categories:

- **Low Risk (0)**
- **High Risk (1)**

The project follows a complete classification workflow, starting with dataset preparation and missing-value handling, followed by model training, class-imbalance handling, hyperparameter tuning and performance evaluation.

Three classification algorithms are implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

The project also evaluates four class-balancing methods and includes a Streamlit dashboard for viewing model performance and evaluation results.

The main focus is on understanding how different classification approaches perform when the dataset contains significantly more low-risk customers than high-risk customers.

## Problem Statement

In customer credit risk analysis, identifying high-risk accounts is important. However, a classification model may perform well on the majority class while failing to identify enough high-risk customers.

This dataset contains an imbalance between Low Risk and High Risk records.

The project investigates how preprocessing, sampling techniques and different machine learning algorithms affect classification performance.

Particular attention is given to **false negatives**, where a high-risk customer is incorrectly classified as low risk.

## Project Objectives

- Understand the customer dataset and identify relevant input features.
- Identify `risk_status` as the target variable.
- Handle missing numeric and categorical values.
- Convert date information into useful numerical features.
- Perform a stratified train-test split.
- Build a Logistic Regression baseline model.
- Apply different techniques to handle class imbalance.
- Train and compare Decision Tree and Random Forest models.
- Tune model parameters using Randomized Search and Grid Search.
- Evaluate models using classification metrics and ROC curves.
- Select a model with consideration for minority-class recall and false negatives.
- Present the analysis through a Streamlit dashboard.

## Key Features

| Feature | Description |
|---|---|
| Dataset analysis | Displays the dataset preview, dimensions and missing-value count |
| Data preprocessing | Handles missing values and transforms date information |
| Baseline classification | Implements Logistic Regression |
| Imbalance handling | Uses Under-Sampling, Over-Sampling, SMOTE and ADASYN |
| Model comparison | Compares Logistic Regression, Decision Tree and Random Forest approaches |
| Hyperparameter tuning | Uses RandomizedSearchCV and GridSearchCV |
| Model evaluation | Calculates Accuracy, Precision, Recall, F1-score and AUC-ROC |
| Confusion matrix | Displays classification outcomes and error counts |
| ROC analysis | Compares ROC curves for trained models |
| Streamlit dashboard | Provides a browser-based interface for running and viewing analysis |

## Project Scope

The current implementation focuses on:

- Binary customer risk classification.
- Structured customer data.
- Supervised machine learning.
- Handling missing values.
- Handling an imbalanced target variable.
- Comparing classification algorithms.
- Evaluating model performance.
- Displaying results through Streamlit.

It is an academic machine learning project and is not a production credit-scoring system.

## Why This Project Is Useful

This project demonstrates several practical machine learning concepts in one workflow.

It helps illustrate:

- Why class imbalance matters in classification.
- Why accuracy alone may not be enough to evaluate a model.
- How different sampling methods affect minority-class performance.
- How Decision Trees and Random Forests can be compared.
- How hyperparameter tuning can improve model selection.
- Why false negatives and false positives have different implications.

---

## Dataset Information

### Dataset Overview

The project uses a customer credit risk dataset stored in:

`data/credit_risk.csv`

| Dataset Property | Value |
|---|---:|
| Total records | 4,600 |
| Total columns | 19 |
| Missing values | 1,044 |
| Target column | `risk_status` |
| Problem type | Binary Classification |

**Dataset source:** The source or original publisher of the CSV was not specified in the supplied project files.

### Target Variable

The target column is `risk_status`.

| Value | Risk Category | Records |
|---:|---|---:|
| 0 | Low Risk | 4,043 |
| 1 | High Risk | 557 |
| | **Total** | **4,600** |

The dataset is imbalanced because the number of Low Risk records is considerably higher than the number of High Risk records.

### Dataset Features

The following table describes the columns available in the supplied CSV.

| Column | Data Type | Description |
|---|---|---|
| `customer_id` | Integer | Customer identifier |
| `age` | Numeric | Customer age |
| `gender` | Categorical | Customer gender category |
| `region` | Categorical | Customer region |
| `employment_type` | Categorical | Employment category |
| `annual_income_inr` | Numeric | Annual income in INR |
| `credit_score` | Numeric | Customer credit score |
| `credit_utilization_ratio` | Numeric | Credit utilization ratio |
| `missed_payments_12m` | Integer | Missed payments in the last 12 months |
| `avg_late_payment_days` | Numeric | Average late payment days |
| `monthly_transaction_count` | Integer | Monthly transaction count |
| `monthly_spend_inr` | Numeric | Monthly spending in INR |
| `cash_advance_count_6m` | Integer | Cash advances in the last six months |
| `complaints_last_6m` | Integer | Complaints in the last six months |
| `failed_login_attempts_3m` | Integer | Failed login attempts in the last three months |
| `account_tenure_months` | Integer | Account tenure in months |
| `last_transaction_date` | Date stored as text | Date of the last transaction |
| `debt_balance_inr` | Integer | Outstanding debt balance in INR |
| `risk_status` | Integer | Target variable: Low Risk or High Risk |

### Data Preprocessing

The implementation applies the following preprocessing steps:

1. **Target validation:** Checks that `risk_status` exists and contains valid binary values.
2. **Customer ID removal:** Removes `customer_id` from the model input features.
3. **Date transformation:** Converts `last_transaction_date` into transaction year, month and day.
4. **Numeric preprocessing:** Applies StandardScaler and KNNImputer with five neighbors.
5. **Categorical preprocessing:** Uses most-frequent-value imputation followed by OneHotEncoder.
6. **Train-test split:** Uses an 80:20 split with stratification and a fixed random state of 42.

The preprocessing transformations are fitted using the training data and then applied to the test data.

---

## Methodology

The project follows this workflow:

```mermaid
flowchart TD
    A["Customer Credit Risk Dataset"] --> B["Dataset Inspection"]
    B --> C["Data Cleaning and Preprocessing"]
    C --> D["Stratified Train-Test Split"]
    D --> E["Logistic Regression Baseline"]
    E --> F["Class Imbalance Handling"]
    F --> G["Decision Tree and Random Forest"]
    G --> H["Hyperparameter Tuning"]
    H --> I["Model Evaluation"]
    I --> J["ROC and AUC Comparison"]
    J --> K["Final Model Selection"]
    K --> L["Streamlit Dashboard"]
```

### 1. Data Inspection

The CSV dataset is loaded using Pandas.

The initial inspection includes:

- Dataset dimensions.
- Column names.
- Data types.
- Missing-value count.
- Target class distribution.

### 2. Data Preprocessing

The dataset is prepared before model training.

Numeric and categorical features are processed separately using Scikit-learn pipelines.

| Feature Type | Preprocessing |
|---|---|
| Numeric | StandardScaler and KNNImputer |
| Categorical | SimpleImputer and OneHotEncoder |
| Date | Converted into year, month and day |
| Identifier | `customer_id` removed |
| Target | `risk_status` |

### 3. Train-Test Split

The dataset is divided into:

- 80% training data.
- 20% testing data.

The split uses:

- `random_state=42`
- `stratify=y`

Stratification helps preserve the target class distribution in both sets.

### 4. Baseline Model

Logistic Regression is used as the baseline classifier.

It provides an initial performance reference before applying class-balancing methods and tree-based algorithms.

### 5. Class Imbalance Handling

Four sampling methods are implemented:

- Random Under-Sampling
- Random Over-Sampling
- SMOTE
- ADASYN

These methods are applied to the training data. The test dataset remains unchanged for evaluation.

### 6. Tree-Based Models

Two tree-based classifiers are trained:

- Decision Tree Classifier
- Random Forest Classifier

Their training and testing accuracy are compared to examine the difference in performance.

### 7. Hyperparameter Tuning

RandomizedSearchCV is applied to Decision Tree and Random Forest models.

The better-performing model family is then selected for further tuning using GridSearchCV.

The search process uses three-fold StratifiedKFold cross-validation and recall as the scoring metric.

### 8. Model Evaluation

The trained models are compared using:

- Accuracy
- Precision
- Recall
- F1-score
- AUC-ROC
- Confusion Matrix
- ROC Curve

### 9. Final Model Selection

The evaluation table is sorted by:

1. Recall
2. F1-score
3. AUC-ROC

The purpose is to give priority to identifying high-risk customers while also considering the overall classification performance and false-positive count.

---

## Algorithms and Techniques

### Classification Algorithms

| Algorithm | Purpose | Implementation |
|---|---|---|
| Logistic Regression | Baseline binary classification | `LogisticRegression(max_iter=1000)` |
| Decision Tree | Tree-based classification | `DecisionTreeClassifier(random_state=42)` |
| Random Forest | Ensemble classification | `RandomForestClassifier(n_estimators=150, random_state=42)` |

### Class-Balancing Techniques

| Technique | Purpose |
|---|---|
| Random Under-Sampling | Reduces the number of majority-class training samples |
| Random Over-Sampling | Increases minority-class training samples through random duplication |
| SMOTE | Generates synthetic minority-class samples |
| ADASYN | Generates synthetic samples with more attention to difficult minority-class examples |

### Hyperparameter Optimization

| Method | Purpose |
|---|---|
| RandomizedSearchCV | Tests selected parameter combinations for Decision Tree and Random Forest |
| GridSearchCV | Searches parameter combinations for the selected model family |
| StratifiedKFold | Maintains class proportions across cross-validation folds |

---

## Evaluation Metrics

The project evaluates models using the following metrics.

| Metric | Meaning |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted high-risk cases that are actually high risk |
| Recall | Proportion of actual high-risk cases correctly identified |
| F1-score | Harmonic mean of precision and recall |
| AUC-ROC | Measures the model's ability to distinguish between the two classes |
| Confusion Matrix | Shows correct and incorrect predictions for each class |

### Understanding Classification Errors

| Error | Meaning in This Project |
|---|---|
| True Positive (TP) | High-risk customer correctly classified as high risk |
| True Negative (TN) | Low-risk customer correctly classified as low risk |
| False Positive (FP) | Low-risk customer incorrectly classified as high risk |
| False Negative (FN) | High-risk customer incorrectly classified as low risk |

**False negatives are particularly important** because they represent high-risk customers missed by the model.

However, reducing false negatives should also be balanced against false positives. A model that identifies more high-risk customers may also incorrectly flag more low-risk customers.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset loading and data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing, classification, model selection and evaluation |
| Imbalanced-learn | Sampling methods for imbalanced data |
| Matplotlib | ROC curve visualization |
| Streamlit | Interactive machine learning dashboard |
| Jupyter Notebook | Practical implementation and experimentation |
| Visual Studio Code | Development environment |
| Git and GitHub | Source code management and project hosting |

### Main Libraries

```python
pandas
numpy
scikit-learn
imbalanced-learn
streamlit
matplotlib
jupyter
```

---

## Project Structure

The following structure matches the organized project files.

```text
Customer_Credit_Risk_Project/
│
├── data/
│   └── credit_risk.csv
│
├── notebooks/
│   └── Risk_Alert_Classifier.ipynb
│
├── src/
│   ├── __init__.py
│   └── risk_model.py
│
├── reports/
│   └── Final_Report_Template.md
│
├── results/
│   └── README.txt
│
├── app.py
├── requirements.txt
├── run_app.bat
└── README.md
```

### Important Files

| File | Description |
|---|---|
| `data/credit_risk.csv` | Customer credit risk dataset |
| `notebooks/Risk_Alert_Classifier.ipynb` | Practical notebook containing questions and implementation |
| `src/risk_model.py` | Data preparation, model training, tuning and evaluation functions |
| `app.py` | Streamlit dashboard |
| `requirements.txt` | Python package dependencies |
| `run_app.bat` | Windows batch file for starting the application |
| `reports/Final_Report_Template.md` | Template for writing the final project report |
| `results/README.txt` | Instructions for storing generated results |
| `README.md` | Project documentation |

---

## Installation and Setup

### Prerequisites

Install the following tools before running the project:

- Python 3.10 or later.
- pip.
- Jupyter Notebook.
- Visual Studio Code (recommended).
- A modern web browser.

The project dependencies are listed in `requirements.txt`. Exact package versions are not pinned.

### 1. Clone the Repository

Replace the placeholder with your actual GitHub repository URL.

```bash
git clone <YOUR_REPOSITORY_URL>
```

### 2. Navigate to the Project Folder

```bash
cd Customer_Credit_Risk_Project
```

### 3. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
```

### 4. Activate the Virtual Environment

```powershell
.venv\Scripts\activate
```

### 5. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 6. Verify the Installation

```powershell
python --version
python -m pip list
```

---

## Running the Project

The project can be used through the Jupyter Notebook or the Streamlit dashboard.

### Option 1: Run the Jupyter Notebook

Start Jupyter from the main project folder:

```powershell
jupyter notebook
```

Open:

```text
notebooks/Risk_Alert_Classifier.ipynb
```

Run the notebook cells in order.

The notebook covers practical questions Q7–Q27, including data preparation, classification, imbalance handling, model tuning and evaluation.

### Option 2: Run the Streamlit Dashboard

From the main project folder, execute:

```powershell
python -m streamlit run src/app.py
```

After the server starts, open the local address displayed in the terminal. The default address is:

```text
http://localhost:8501
```

### Using the Dashboard

1. Open the Streamlit application in your browser.
2. Upload `data/credit_risk.csv` using the sidebar.
3. Select the number of Randomized Search iterations.
4. Click **Run model analysis**.
5. Wait for model training and evaluation to finish.
6. Review the performance table, confusion matrix and ROC curves.
7. Download the model evaluation table if required.

### Option 3: Run on Windows Using the Batch File

You can also start the dashboard by double-clicking:

```text
run_app.bat
```

The batch file installs the listed dependencies and launches the Streamlit application.

---

## Streamlit Dashboard

The Streamlit application provides a browser-based interface for exploring the dataset and viewing model evaluation results.

### Dashboard Features

| Section | Information Displayed |
|---|---|
| Dataset Overview | Total customers, column count and missing values |
| Dataset Preview | First ten dataset records |
| Risk Distribution | Counts of Low Risk and High Risk records |
| Model Performance | Evaluation metrics for trained models |
| Selected Model | Model selected by the implemented ranking method |
| Confusion Matrix | True positives, true negatives, false positives and false negatives |
| ROC Curve | ROC comparison for trained models |
| Training vs Testing | Accuracy comparison for Decision Tree and Random Forest |
| Tuning Details | Best parameters from Randomized Search and Grid Search |

---

## Results and Performance

The project generates model evaluation results when the notebook or Streamlit application is executed.

**Actual performance values are not included here** because they depend on running the model training and evaluation process. No accuracy, recall, F1-score or AUC-ROC values have been assumed.

### Model Comparison

Use the evaluation table generated by the project to complete the following:

| Model | Accuracy | Precision | Recall | F1-score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | Run model | Run model | Run model | Run model | Run model |
| Under-Sampling | Run model | Run model | Run model | Run model | Run model |
| Over-Sampling | Run model | Run model | Run model | Run model | Run model |
| SMOTE | Run model | Run model | Run model | Run model | Run model |
| ADASYN | Run model | Run model | Run model | Run model | Run model |
| Decision Tree | Run model | Run model | Run model | Run model | Run model |
| Random Forest | Run model | Run model | Run model | Run model | Run model |
| Tuned Decision Tree | Run model | Run model | Run model | Run model | Run model |
| Tuned Random Forest | Run model | Run model | Run model | Run model | Run model |
| Grid Search Best Model | Run model | Run model | Run model | Run model | Run model |

*Replace the placeholders with the actual values produced by your execution. If a sampling method fails to train, record that result rather than entering an invented score.*

### Important Observations to Record

After running the project, document:

- Which model achieved the highest minority-class recall?
- Which model achieved the best F1-score?
- Which model achieved the highest AUC-ROC?
- How did the sampling methods affect false positives?
- Was there a noticeable difference between training and testing accuracy?
- Which model was selected by the implemented ranking method?
- How many false negatives remained in the final confusion matrix?

### Saving Results

Save generated evaluation tables, plots and other output files in:

```text
results/
```

Complete the final report using:

```text
reports/Final_Report_Template.md
```

---

## Project Visualizations

No separate screenshot image files were included in the supplied project archive. The following section is reserved for actual screenshots from the running application.

Add screenshots to the repository before replacing these placeholders.

### 01. Dashboard Overview

> Screenshot placeholder — add a screenshot showing the Streamlit dashboard and dataset overview.

### 02. Model Performance

> Screenshot placeholder — add a screenshot showing the model evaluation comparison table.

### 03. Confusion Matrix

> Screenshot placeholder — add a screenshot showing the selected model's confusion matrix.

### 04. ROC Curve Comparison

> Screenshot placeholder — add a screenshot showing the ROC curve comparison.

### 05. Final Model Evaluation

> Screenshot placeholder — add a screenshot showing the final model and its evaluation results.

---

## Future Improvements

Possible improvements for future versions include:

- Add interactive feature exploration and more detailed exploratory data analysis.
- Add precision-recall curves for imbalanced classification.
- Add configurable classification thresholds.
- Include feature-importance visualization for tree-based models.
- Add model persistence using joblib or pickle.
- Allow users to load a saved model instead of retraining every time.
- Add downloadable confusion matrix and ROC plots.
- Add automated validation for uploaded datasets.
- Add unit tests for data preprocessing and model evaluation.
- Pin dependency versions for more reproducible installations.
- Explore additional classification algorithms and validation strategies.

These are proposed enhancements and are not claimed as existing functionality.

## Limitations

- The dataset contains an imbalanced target variable.
- The original dataset source is not specified in the project files.
- Model performance must be verified by running the project.
- Hyperparameter search results can vary with dependency versions and execution settings.
- The current dashboard accepts a CSV upload and trains models during the analysis run.
- The model has not been established as suitable for real-world lending decisions.

---

## Author

**Prince**

Diploma Student — Vidhyadeep University

**Areas of Interest:** Python, Data Analysis, Machine Learning and Artificial Intelligence.

- GitHub: [PrinceV68](https://github.com/PrinceV68)

*Add your LinkedIn and portfolio links here when available.*

---

## License

No license file was included in the supplied project. Add a `LICENSE` file if you intend to distribute the project under a specific open-source license.

---

<div align="center">

![Footer](https://capsule-render.vercel.app/api?type=waving&color=0:0891B2,50:2563EB,100:7C3AED&height=120&section=footer)

### Customer Credit Risk Analysis

**Turning customer data into meaningful risk insights through machine learning.**

<sub>Built with Python · Scikit-learn · Imbalanced-learn · Streamlit</sub>

</div>