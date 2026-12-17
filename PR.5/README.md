<div align="center">

# 🎓 Smart Outcome Predictor

### An interactive machine learning project for understanding and predicting online student outcomes

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/scikit--learn-Machine%20Learning-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/XGBoost-Boosting-189B65" alt="XGBoost" />
  <img src="https://img.shields.io/badge/Project-Student%20Portfolio-7952B3" alt="Student project" />
</p>

**Explore the data · Compare ensemble models · Predict student outcomes**

[Overview](#-project-overview) · [Features](#-application-highlights) · [Workflow](#-machine-learning-workflow) · [Run](#-getting-started) · [Deploy](#-deploy-on-streamlit-community-cloud)

</div>

---

## 📌 Project overview

**Smart Outcome Predictor** is a student-focused machine learning project built around a dataset of **5,200 online learners**. It explores how learner activity, course details and assessment performance relate to course outcomes.

The project addresses two prediction tasks:

| Prediction task | Target column | What it predicts |
|---|---|---|
| **Classification** | `completion_status` | Whether a learner completes the course (`0` = Not completed, `1` = Completed) |
| **Regression** | `final_score` | A learner's estimated final score on a 0–100 scale |

The project includes a Jupyter Notebook for the analysis and an interactive Streamlit application for exploring the dataset, reviewing model performance and trying predictions.

> [!NOTE]
> Predictions are estimates produced from the supplied dataset. They should not be treated as guaranteed results or as decisions about a real learner.

## ✨ Application highlights

- **Dataset overview** — view key dataset statistics and explore student records.
- **Visual exploration** — inspect course completion and final-score distributions.
- **Model evaluation** — compare classification and regression models using task-appropriate metrics.
- **Interactive prediction** — enter learner and course details to estimate completion status and final score.
- **Best-model selection** — the app selects the classification model with the highest F1-score and the regression model with the lowest RMSE on its held-out test set.
- **CSV export** — download the dataset preview as a CSV file from the Dataset page.

## 🖥️ Application preview

<p align="center">
  <img src="screenshots/app_dashboard_preview.png" alt="Smart Outcome Predictor application navigation preview" width="92%" />
</p>

<details>
<summary><strong>📊 View dataset charts</strong></summary>

**Course completion distribution**

![Completion distribution](screenshots/completion_distribution.png)

**Final score distribution**

![Final score distribution](screenshots/final_score_distribution.png)

**Average score by course category**

![Average score by category](screenshots/average_score_by_category.png)

</details>

> The dashboard image above is a navigation preview. The chart images are included as project visuals; run the application to see the live interactive dashboard.

## 🧠 Machine learning workflow

The notebook and application follow a practical machine learning workflow:

```mermaid
flowchart TD
    A[Student dataset - Excel] --> B[Load and inspect data]
    B --> C[Select features and target columns]
    C --> D[Preprocess data]
    D --> E[Train-test split]
    E --> F[Train classification models]
    E --> G[Train regression models]
    F --> H[Evaluate classification metrics]
    G --> I[Evaluate regression metrics]
    H --> J[Select best classification model]
    I --> K[Select best regression model]
    J --> L[Streamlit prediction interface]
    K --> L
```

### Data preparation

- `student_id` is excluded from model inputs.
- `completion_status` and `final_score` are used as separate target columns.
- `course_start_date` is converted into `start_month` and `start_year` features.
- Numeric missing values are handled using median imputation.
- Categorical missing values are handled using most-frequent imputation.
- Categorical features are encoded using one-hot encoding; numeric features are scaled.

### Models included

<details open>
<summary><strong>Classification — 7 models</strong></summary>

| Model | Approach |
|---|---|
| Decision Tree | Tree-based classification |
| Bagging | Bootstrap aggregation |
| AdaBoost | Adaptive boosting |
| XGBoost | Gradient-boosted trees |
| Hard Voting | Majority voting across estimators |
| Soft Voting | Average predicted class probabilities |
| Stacking | Combines base estimators using a final estimator |

**Evaluation metrics:** Accuracy, Precision, Recall, F1-score and ROC-AUC.

</details>

<details>
<summary><strong>Regression — 5 models</strong></summary>

| Model | Approach |
|---|---|
| Decision Tree | Tree-based regression |
| Bagging | Bootstrap aggregation |
| AdaBoost | Adaptive boosting |
| XGBoost | Gradient-boosted trees |
| Stacking | Combines base regressors using a final estimator |

**Evaluation metrics:** MAE, RMSE and R² score.

</details>

### Evaluation setup

- Test size: **20%** (80% training / 20% testing).
- Random state: **42**.
- Classification split: stratified by `completion_status`.
- Classification model selection: highest **F1-score**.
- Regression model selection: lowest **RMSE**.

The Streamlit app trains and caches the models when the Model Evaluation or Predict Student Outcome page is opened for the first time in a session. Initial model training may take a little time.

## 🗂️ Dataset

The supplied Excel dataset is stored at `Data/Smart_Outcome_Predictor_Dataset_5200.xlsx`.

It contains **5,200 records and 19 columns**, covering learner demographics, course information, engagement activity and assessment performance, alongside the two target columns.

| Data group | Examples used by the project |
|---|---|
| Learner information | Age, country/region, education background |
| Course information | Course level, course category, start date, week of year |
| Learning activity | Sessions, time spent, videos watched, forum posts |
| Assessment activity | Quiz attempts, assignments submitted, average quiz score |
| Engagement | Attendance rate |
| Prediction targets | Completion status and final score |

## 🛠️ Technology stack

| Tool / library | Purpose |
|---|---|
| Python | Main programming language |
| Pandas & NumPy | Data loading and preparation |
| Matplotlib | Data visualisation |
| Scikit-learn | Preprocessing, machine learning models and evaluation |
| XGBoost | Gradient boosting models |
| Streamlit | Interactive web application |
| Jupyter Notebook | Step-by-step project analysis |
| openpyxl | Reading the Excel dataset |

## 📁 Project structure

```text
Smart_Outcome_Predictor_Submission/
│
├── app.py
├── requirements.txt
├── run_app.bat
├── README.md
├── .gitignore
│
├── .streamlit/
│   └── config.toml
│
├── Data/
│   └── Smart_Outcome_Predictor_Dataset_5200.xlsx
│
├── Notebook/
│   └── Smart_Outcome_Predictor.ipynb
│
├── screenshots/
│   ├── app_dashboard_preview.png
│   ├── average_score_by_category.png
│   ├── completion_distribution.png
│   └── final_score_distribution.png
│
└── Theory/
```

## 🚀 Getting started

Follow these steps to run the project on your computer.

### 1. Download the project

Clone your GitHub repository or extract the downloaded ZIP file. Open a terminal inside the `Smart_Outcome_Predictor_Submission` project folder.

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

### 3. Install the required libraries

```bash
pip install -r requirements.txt
```

### 4. Start the Streamlit application

```bash
streamlit run app.py
```

Streamlit will provide a local URL, usually `http://localhost:8501`. Open it in your browser.

<details>
<summary><strong>Windows shortcut</strong></summary>

You can also run the included `run_app.bat` file from File Explorer to start the application on Windows.

</details>

### 5. Open the Jupyter Notebook

To work through the analysis notebook:

```bash
jupyter notebook
```

Open `Notebook/Smart_Outcome_Predictor.ipynb` and run the cells from top to bottom. Make sure the dataset is available at the path expected by the notebook.

## ☁️ Deploy on Streamlit Community Cloud

You can publish the application using GitHub and Streamlit Community Cloud.

1. Create a GitHub repository and upload the project folder contents.
2. Keep the `Data/` directory and Excel dataset in the repository. The app expects the dataset at `Data/Smart_Outcome_Predictor_Dataset_5200.xlsx` relative to `app.py`.
3. Visit [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
4. Choose **Create app**.
5. Select your repository, branch (usually `main`) and main file path: `app.py`.
6. Deploy the application and wait for dependencies and the app to start.
7. Open the deployed app and copy its public URL into your project repository description or submission.

> [!TIP]
> Keep `requirements.txt`, `app.py` and the `Data/` folder in the repository. If the app cannot find the Excel file after deployment, check that the folder and file names match the paths shown above, including capital letters.

## ✅ Project checklist

Use this checklist before submitting or publishing the project:

- [ ] Run the notebook from the first cell to the last cell.
- [ ] Confirm that the dataset loads correctly.
- [ ] Run `streamlit run app.py` and test each page.
- [ ] Check the classification and regression evaluation tables.
- [ ] Try the prediction form with sample inputs.
- [ ] Confirm that the CSV download works.
- [ ] Upload the complete project structure to GitHub.
- [ ] Deploy the app on Streamlit Community Cloud.
- [ ] Add the live application URL to the repository.
- [ ] Capture fresh screenshots of the running application for final evidence.

## ⚠️ Limitations

- Model performance is measured using the supplied dataset and the project's train-test split; it does not establish real-world or future performance.
- Predictions depend on the patterns present in the training data and may not generalise to every learner or course.
- The application uses the first dataset row's course start date to populate the derived start-month and start-year values for prediction inputs.
- Models are trained when evaluation or prediction is first accessed, so the first visit to those pages can take longer.
- This is an educational project, not a production student assessment or intervention system.

## 👨‍💻 About this project

Smart Outcome Predictor demonstrates a complete beginner-friendly machine learning workflow: data preparation, classification, regression, model evaluation and deployment through a Streamlit interface.

If you use or extend this project, you can improve it by adding model persistence, cross-validation, feature-importance explanations and additional validation on unseen data.

---

<div align="center">

**Thank you for checking out Smart Outcome Predictor!**

[⬆ Back to top](#-smart-outcome-predictor)

</div>
