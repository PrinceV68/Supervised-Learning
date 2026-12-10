<div align="center">

# 🏡 House Price Prediction

### Supervised Learning · Regression · Python

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1000&color=2878FF&center=true&vCenter=true&width=650&lines=Exploring+the+data.;Preparing+features+for+machine+learning.;Training+five+regression+models.;Comparing+predictions+with+real+prices." alt="Animated project description" />
</a>

<br/>

![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Project-Completed-2EA44F?style=for-the-badge)

**A practical machine-learning project that uses property information to estimate house sale prices.**

</div>

---

## ✨ About the project

House prices are affected by several details, such as the size of the property, its overall quality, garage facilities and construction features. In this project, I explore a housing dataset and build regression models to understand how these details relate to the final sale price.

The goal was not just to train a model. I followed the main steps of a supervised learning workflow: understanding the problem, exploring the data, preparing useful features, training different models and comparing their predictions.

> **Project question:** Can we estimate a house's sale price from the information available about that property?

## 🎯 Project at a glance

| Item | Details |
|---|---|
| Project type | Supervised Machine Learning |
| Problem type | Regression |
| Main target | `SalePrice` |
| Dataset | Prepared House Prices / Ames Housing data |
| Dataset size | 1,460 rows before cleaning |
| Validation split | 80% training · 20% validation |
| Models | Linear Regression, Ridge, Lasso, Random Forest, XGBoost |
| Main evaluation | RMSE, MAE and R² |
| Final model from this run | Lasso Regression |

## 🧠 What I worked on

<details>
<summary><strong>01 · Problem framing and theory</strong></summary>

- Understood why house-price prediction is a regression problem.
- Reviewed supervised learning, features and target variables.
- Learned the difference between regression and classification.
- Reviewed overfitting, underfitting and evaluation metrics.

</details>

<details>
<summary><strong>02 · Exploratory Data Analysis (EDA)</strong></summary>

- Checked dataset shape, column types and summary statistics.
- Inspected missing values and numerical distributions.
- Looked at skewed features and categorical feature counts.
- Studied correlations and relationships with `SalePrice`.

</details>

<details>
<summary><strong>03 · Data preprocessing and feature engineering</strong></summary>

- Handled missing numerical and categorical values.
- Reviewed unusual records before model training.
- Created useful features such as `TotalSF`, `HouseAge` and `RemodelAge`.
- Converted quality-related columns into numerical values.
- Encoded categorical columns and transformed highly skewed numerical features.

</details>

<details>
<summary><strong>04 · Model training</strong></summary>

Five regression models were trained and compared:

1. Linear Regression
2. Ridge Regression
3. Lasso Regression
4. Random Forest Regressor
5. XGBoost Regressor

</details>

<details>
<summary><strong>05 · Evaluation and model review</strong></summary>

- Compared validation RMSE, MAE and R².
- Used cross-validation to review model performance.
- Tried RandomizedSearchCV for Random Forest tuning.
- Reviewed feature importance and residual behaviour.
- Saved the selected fitted model as a pickle file.

</details>

## 📊 Model comparison

The following scores are from the notebook's recorded 80/20 train-validation run.

| Model | RMSE ↓ | MAE ↓ | R² ↑ |
|---|---:|---:|---:|
| **Lasso Regression** | **19,898.94** | 14,318.77 | **0.928** |
| XGBoost | 20,124.66 | **14,169.88** | 0.928 |
| Ridge Regression | 20,272.02 | 14,553.82 | 0.927 |
| Linear Regression | 20,350.10 | 14,574.28 | 0.927 |
| Random Forest | 23,549.88 | 16,072.27 | 0.902 |

**Result:** Lasso had the lowest validation RMSE in this run, so it was selected and saved as the final model. XGBoost had a slightly lower MAE. The best model can differ when the data split or settings change.

### Understanding the metrics

- **RMSE:** Measures prediction error and gives larger errors extra weight. Lower is better.
- **MAE:** Shows the average absolute difference between actual and predicted prices. Lower is better.
- **R²:** Shows how much of the variation in sale prices is explained by the model. A value closer to 1 is generally better.

## 🗂️ Repository structure

```text
house-price-prediction/
│
├── data/
│   ├── house_prices.csv
│   └── README.md
│
├── HousePrice_SupervisedLearning.ipynb
├── house_price_model.pkl
├── summary_report.md
├── requirements.txt
├── .gitignore
└── README.md
```

| File | Purpose |
|---|---|
| `HousePrice_SupervisedLearning.ipynb` | Main notebook containing the workflow and results |
| `data/house_prices.csv` | Prepared dataset used by the notebook |
| `house_price_model.pkl` | Saved fitted Lasso model from the recorded run |
| `summary_report.md` | Short written summary of the project and findings |
| `requirements.txt` | Python libraries needed to run the project |
| `.gitignore` | Files and folders Git should ignore |

## ⚙️ Getting started

### 1. Clone this repository

Replace the URL below with your GitHub repository URL after creating the repository.

```bash
git clone https://github.com/YOUR-USERNAME/house-price-prediction.git
cd house-price-prediction
```

### 2. Create a virtual environment (recommended)

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the required libraries

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Open the notebook

```bash
jupyter notebook
```

Open `HousePrice_SupervisedLearning.ipynb` and run the cells from top to bottom. Keep the `data` folder in the same location as the notebook. The notebook creates its own training and validation split, so separate `train.csv` and `test.csv` files are not needed.

## 🔄 Project workflow

```mermaid
flowchart TD
    A[House price dataset] --> B[Explore the data]
    B --> C[Clean missing and unusual values]
    C --> D[Create and prepare features]
    D --> E[Train five regression models]
    E --> F[Evaluate and compare results]
    F --> G[Select Lasso from this run]
    G --> H[Save the fitted model]
```

## 💾 Using the saved model

The file `house_price_model.pkl` stores the fitted estimator selected in the notebook. It expects the same prepared feature columns and order used during training. The notebook includes the preprocessing steps and a prediction example for validation records.

Do not send a raw, unprocessed house record directly to the pickle file. For a reusable prediction application, the preprocessing steps should be saved and applied together with the estimator.

## 📌 What I learned

- How a supervised learning regression problem is framed.
- Why data cleaning and feature preparation matter before training.
- How Linear, Ridge and Lasso regression differ from tree-based models.
- How to compare models using RMSE, MAE and R².
- Why validation and residual checks are important before trusting predictions.

## ⚠️ Dataset, limitations and responsible use

- The included CSV is a prepared subset of the Kaggle House Prices / Ames Housing training data, with selected columns for this practical. The target column is `SalePrice`.
- The recorded report notes that two unusual records were removed during cleaning, leaving 1,458 records for the modelling workflow.
- Scores are based on one validation split and should not be treated as guaranteed future performance.
- The dataset represents a particular housing market and time period. It may not reflect current prices or other locations.
- This is an educational machine-learning project, not a professional property valuation service.
- If you redistribute the dataset, review and follow the original dataset's terms.

Dataset source: [Kaggle – House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data).

## 🚀 Future improvements

- Save preprocessing and the estimator together as one complete pipeline.
- Test the model with additional validation strategies.
- Compare further feature-selection and tuning approaches.
- Build a small interface where users can enter house details and view an estimated price.

## 👤 Author

**Prince Vaghasiya**  
Student · Machine Learning & Data Science

> Update this section with your GitHub profile link before publishing.

---

<div align="center">

**Thanks for checking out this project!**

<sub>Built as a hands-on learning project using Python and supervised machine learning.</sub>

</div>
