<div align="center">

# Message Intelligence System

### Machine Learning-Based Spam Message Classification

**A supervised learning project for analysing message-related features and distinguishing spam from legitimate messages.**

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/Streamlit-Interface-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter" />
</p>

[Project Overview](#-project-overview) · [Results](#-model-results) · [Visual Gallery](#-visual-gallery) · [Project Structure](#-project-structure)

</div>

---

## ✦ Project Overview

**Message Intelligence System** explores how machine learning can use message, sender, and time-related attributes to classify records into two categories:

- **Legitimate (0)**
- **Spam (1)**

The project brings together dataset exploration, feature selection, data preprocessing, classifier comparison, model evaluation, and a Streamlit-based prediction interface. The practical work is documented in a Jupyter Notebook, with the selected model and supporting project resources included in this repository.

## ◈ At a Glance

| Project detail | Description |
|:--|:--|
| **Project type** | Supervised machine learning · Binary classification |
| **Dataset** | 5,200 records · 16 columns |
| **Target variable** | `spam_label` |
| **Model features** | 12 numerical attributes |
| **Classifiers evaluated** | KNN, KNN Manhattan, Linear SVM, RBF SVM, Gaussian Naive Bayes |
| **Selected application model** | RBF-kernel Support Vector Machine |
| **Prediction interface** | Streamlit |

<details>
<summary><strong>Explore the 12 model features</strong></summary>

| Feature | Meaning |
|:--|:--|
| `message_length` | Length of the message |
| `word_count` | Number of words |
| `num_urls` | Number of URLs |
| `num_digits` | Number of digits |
| `num_special_chars` | Number of special characters |
| `spam_keyword_score` | Spam-related keyword score |
| `legit_keyword_score` | Legitimate keyword score |
| `sender_activity_score` | Sender activity score |
| `sender_account_age_days` | Sender account age in days |
| `messages_sent_last_24h` | Messages sent during the previous 24 hours |
| `hour_of_day` | Hour associated with the message |
| `day_of_week` | Day of the week |

The dataset also contains `message_id`, `message_text`, and `timestamp`. These columns are retained in the source dataset but are not direct inputs to the trained classification model.

</details>

## ⌁ Visual Gallery

A selection of analytical visuals generated from the project dataset and notebook.

<div align="center">

<a href="screenshots/dataset_overview.png"><img src="screenshots/dataset_overview.png" alt="Dataset overview" width="48%"></a>
<a href="screenshots/model_comparison.png"><img src="screenshots/model_comparison.png" alt="Classifier comparison chart" width="48%"></a>

<a href="screenshots/rbf_svm_confusion_matrix.png"><img src="screenshots/rbf_svm_confusion_matrix.png" alt="RBF SVM confusion matrix" width="48%"></a>
<a href="screenshots/train_test_split.png"><img src="screenshots/train_test_split.png" alt="Training and testing split" width="48%"></a>

<sub>Select an image to view it at full size.</sub>

</div>

## ◉ Machine Learning Workflow

```mermaid
flowchart TD
    A[Message Intelligence Dataset] --> B[Data Exploration]
    B --> C[Select 12 Numerical Features]
    C --> D[Stratified Train-Test Split]
    D --> E[Median Imputation and Scaling]
    E --> F[Train Classifiers]
    F --> G[Evaluate and Compare Models]
    G --> H[Selected RBF SVM]
    H --> I[Streamlit Prediction Interface]
```

<details>
<summary><strong>Data preparation and evaluation</strong></summary>

- The target column is `spam_label`.
- The classification task uses 12 numerical input features.
- The data is divided into stratified training and testing subsets using an 80:20 split.
- Missing numerical values are handled with median imputation.
- Numerical values are scaled using `StandardScaler` as part of the model preparation workflow.
- Classifiers are assessed using accuracy, precision, recall, F1-score, and confusion matrices.

</details>

## ▣ Models Evaluated

| Classifier | Learning approach |
|:--|:--|
| **K-Nearest Neighbours (KNN)** | Distance-based classification using nearby observations |
| **KNN — Manhattan distance** | KNN using Manhattan distance to compare observations |
| **Linear Support Vector Machine** | Margin-based classification with a linear decision boundary |
| **RBF Support Vector Machine** | Kernel-based classification for non-linear decision boundaries |
| **Gaussian Naive Bayes** | Probabilistic classification based on feature distributions |

## ◈ Model Results

The saved evaluation output reports the following results for the supplied train-test split:

| Model | Accuracy | Precision | Recall | F1-score |
|:--|--:|--:|--:|--:|
| KNN | 100% | 100% | 100% | 100% |
| KNN Manhattan | 100% | 100% | 100% | 100% |
| Linear SVM | 100% | 100% | 100% | 100% |
| RBF SVM | 100% | 100% | 100% | 100% |
| Gaussian Naive Bayes | 100% | 100% | 100% | 100% |

<details>
<summary><strong>How to interpret these results</strong></summary>

These values describe performance on the provided dataset and the specific split used in the notebook. Identical perfect scores across different classifiers should be interpreted cautiously. They do not establish that the models will achieve the same performance on independent messages or real-world data. Additional validation using a separate, representative dataset is necessary before making broader performance claims.

</details>

The RBF-kernel SVM is the model saved for the Streamlit prediction interface.

## ◉ Prediction Interface

The Streamlit application provides a form for entering the 12 numerical features and displays the predicted class together with the model-estimated spam probability.

**Current application scope:** the interface works with numerical feature values. It does not accept raw message text for direct classification, nor does it automatically extract the 12 numerical features from a typed message.

## ⌘ Technology Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=plotly&logoColor=white" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white" alt="Jupyter" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
</p>

| Tool | Role in the project |
|:--|:--|
| **Python** | Core programming language |
| **Pandas & NumPy** | Data handling and numerical operations |
| **Matplotlib** | Data visualisation |
| **Scikit-learn** | Preprocessing, classification, and evaluation |
| **Jupyter Notebook** | Practical analysis and experimentation |
| **Streamlit** | Interactive prediction interface |
| **Joblib** | Saving and loading the trained model |

## ⌘ Repository Contents

<details open>
<summary><strong>View project structure</strong></summary>

```text
Message_Intelligence_System/
│
├── data/
│   └── Message_Intelligence_Dataset_5200.xlsx
│
├── docs/
│   └── Theory_Concepts.pdf
│
├── models/
│   ├── feature_columns.json
│   └── message_intelligence_model.joblib
│
├── notebooks/
│   └── Message_Intelligence_System.ipynb
│
├── outputs/
│   └── model_comparison.csv
│
├── screenshots/
│   ├── dataset_overview.png
│   ├── model_comparison.png
│   ├── rbf_svm_confusion_matrix.png
│   └── train_test_split.png
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

</details>

## ⇢ Project Resources

| Resource | Description |
|:--|:--|
| [Jupyter Notebook](notebooks/Message_Intelligence_System.ipynb) | Practical implementation and analysis |
| [Dataset](data/Message_Intelligence_Dataset_5200.xlsx) | Message Intelligence dataset |
| [Theory Notes](docs/Theory_Concepts.pdf) | Supporting machine learning concepts |
| [Model Comparison](outputs/model_comparison.csv) | Saved classifier evaluation metrics |
| [Trained Model](models/message_intelligence_model.joblib) | RBF SVM model used by the application |
| [Feature Configuration](models/feature_columns.json) | Input feature order used by the model |
| [Streamlit Application](app.py) | Prediction interface source code |

## ◈ Project Scope

This repository presents an educational machine learning implementation. Its predictions depend on the dataset, selected numerical features, and trained model. The displayed probability is a model estimate—not a guarantee or definitive assessment of a message. The project is not intended for production, security, or other high-stakes decision-making.

---

<div align="center">

**Message Intelligence System**  
*Machine Learning · Binary Classification · Python · Streamlit*

<sub>Academic project developed for practical learning and model evaluation.</sub>

</div>
