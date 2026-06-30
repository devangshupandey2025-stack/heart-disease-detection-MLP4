<div align="center">

# ❤️ Heart Disease Prediction using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.0-orange?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![PRs](https://img.shields.io/badge/PRs-Welcome-blue)

**An end-to-end machine learning pipeline to predict the presence of heart disease using clinical attributes from the UCI Heart Disease dataset.**

[![Made with Python](https://img.shields.io/badge/Made%20with-Python-red)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![Kaggle Dataset](https://img.shields.io/badge/Dataset-Kaggle-blue)](https://www.kaggle.com/datasets)

</div>

---

## 📋 Project Overview

Cardiovascular diseases are the leading cause of death globally. Early detection through machine learning can assist healthcare professionals in making timely clinical decisions. This project builds a complete ML pipeline that:

- Downloads the UCI Heart Disease dataset using **KaggleHub**
- Performs thorough **Exploratory Data Analysis (EDA)** and **Data Visualization**
- Trains and compares **three classification models**: Logistic Regression, Decision Tree, and Random Forest
- Evaluates models using standard classification metrics
- Extracts **feature importance** to identify key clinical indicators
- Performs **hyperparameter tuning** with RandomizedSearchCV to optimize the best model
- Saves the final trained model using **Joblib** for deployment

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Automated Data Download** | Fetches dataset directly from Kaggle using `kagglehub` |
| **EDA Pipeline** | Statistical summaries, missing value analysis, correlation studies |
| **Rich Visualizations** | Correlation heatmaps, distribution plots, model comparison charts |
| **Multi-Model Comparison** | Logistic Regression, Decision Tree, and Random Forest classifiers |
| **Comprehensive Evaluation** | Accuracy, Precision, Recall, F1-Score, Confusion Matrix |
| **Feature Importance** | Identifies the most influential clinical features |
| **Hyperparameter Tuning** | RandomizedSearchCV for optimal model configuration |
| **Model Persistence** | Saves the best model as `.pkl` file using Joblib |

---

## 📁 Folder Structure

```
Heart_Disease_Prediction/
│
├── data/
│   ├── raw/                    # Raw downloaded dataset
│   └── processed/              # Cleaned and processed data
│
├── models/
│   └── best_random_forest.pkl  # Serialized best model
│
├── notebooks/                  # Jupyter notebooks for exploration
│
├── outputs/
│   ├── plots/                  # Generated visualizations
│   └── reports/                # Evaluation reports
│
├── src/
│   ├── download_data.py        # Dataset download via KaggleHub
│   ├── data_loader.py          # Data loading utilities
│   ├── exploration.py          # Exploratory Data Analysis
│   ├── visualization.py        # Data visualization functions
│   ├── preprocessing.py        # Data cleaning and preprocessing
│   ├── model.py                # Model training pipeline
│   ├── evaluation.py           # Model evaluation metrics
│   ├── feature_importance.py   # Feature importance extraction
│   ├── hyperparameter_tuning.py# Hyperparameter optimization
│   └── save_model.py           # Model serialization
│
├── main.py                     # Main pipeline orchestration
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── .gitignore                  # Git ignore rules
└── LICENSE                     # MIT License
```

---

## 🔄 Workflow

```mermaid
flowchart TD
    A[Download Dataset<br/>KaggleHub] --> B[Load Dataset<br/>Pandas]
    B --> C[Exploratory Data Analysis<br/>Statistical Summary]
    C --> D[Data Visualization<br/>Matplotlib & Seaborn]
    D --> E[Preprocessing<br/>Remove Duplicates]
    E --> F[Train-Test Split<br/>80-20 Split]
    F --> G[Train Models]
    G --> H[Logistic Regression]
    G --> I[Decision Tree]
    G --> J[Random Forest]
    H --> K[Evaluate & Compare]
    I --> K
    J --> K
    K --> L[Feature Importance<br/>Random Forest]
    L --> M[Hyperparameter Tuning<br/>RandomizedSearchCV]
    M --> N[Save Best Model<br/>Joblib]

    style A fill:#e1f5fe
    style K fill:#fff3e0
    style L fill:#f3e5f5
    style M fill:#e8f5e9
    style N fill:#fce4ec
```

---

## 📊 Dataset Description

**UCI Heart Disease Dataset**

The dataset contains **918 instances** and **11 clinical features** used to predict the presence of heart disease. Each record represents a patient, and the target variable indicates the presence (`1`) or absence (`0`) of heart disease.

| Feature | Description | Type |
|---------|-------------|------|
| `age` | Age of the patient (years) | Numerical |
| `sex` | Gender (1 = Male, 0 = Female) | Categorical |
| `cp` | Chest Pain Type (0–3) | Categorical |
| `trestbps` | Resting Blood Pressure (mm Hg) | Numerical |
| `chol` | Serum Cholesterol (mg/dl) | Numerical |
| `fbs` | Fasting Blood Sugar > 120 mg/dl (1 = True, 0 = False) | Categorical |
| `restecg` | Resting ECG Results (0–2) | Categorical |
| `thalach` | Maximum Heart Rate Achieved | Numerical |
| `exang` | Exercise-Induced Angina (1 = Yes, 0 = No) | Categorical |
| `oldpeak` | ST Depression Induced by Exercise | Numerical |
| `slope` | Slope of Peak Exercise ST Segment (0–2) | Categorical |
| `ca` | Number of Major Vessels (0–4) | Numerical |
| `thal` | Thalassemia Type (0–3) | Categorical |
| `target` | Heart Disease Present (1 = Yes, 0 = No) | Target |

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|------------|
| **Language** | Python 3.8+ |
| **Data Handling** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Machine Learning** | scikit-learn |
| **Data Source** | KaggleHub |
| **Model Persistence** | Joblib |

---

## ⚙️ Installation Guide

### Prerequisites

- Python 3.8 or higher
- pip package manager
- Git (optional)

### Step 1: Clone the Repository

```bash
git clone https://github.com/devangshupandey2025-stack/Heart_Disease_Prediction.git
cd Heart_Disease_Prediction
```

### Step 2: Create a Virtual Environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Kaggle API

This project uses **KaggleHub** to download the dataset. Ensure you have a Kaggle account and API credentials configured:

```bash
pip install kagglehub
# Place your kaggle.json in ~/.kaggle/ (Windows: C:\Users\<username>\.kaggle\)
```

---

## 🚀 Usage Instructions

### Run the Complete Pipeline

```bash
python main.py
```

### Run Individual Modules

```python
# Download and load data
from src.download_data import download_dataset
from src.data_loader import load_data

# Perform EDA
from src.exploration import perform_eda

# Generate visualizations
from src.visualization import generate_plots

# Preprocess data
from src.preprocessing import preprocess_data

# Train models
from src.model import train_models

# Evaluate models
from src.evaluation import evaluate_models

# Extract feature importance
from src.feature_importance import get_feature_importance

# Hyperparameter tuning
from src.hyperparameter_tuning import tune_hyperparameters

# Save model
from src.save_model import save_best_model
```

---

## 🔄 Project Pipeline

### Step 1: Data Download
The dataset is automatically downloaded from Kaggle using `kagglehub` and stored in the `data/raw/` directory.

### Step 2: Exploratory Data Analysis
- Statistical summary of all features
- Missing value detection and handling
- Data type verification
- Target variable distribution analysis

### Step 3: Data Visualization
- Correlation heatmap to identify feature relationships
- Distribution plots for numerical features
- Count plots for categorical features
- Target variable balance analysis

### Step 4: Preprocessing
- Removal of duplicate records
- Feature encoding (if required)
- Train-test split (80% training, 20% testing)

### Step 5: Model Training
Three classifiers are trained and evaluated:
1. **Logistic Regression** — Linear baseline model
2. **Decision Tree** — Non-linear tree-based model
3. **Random Forest** — Ensemble of decision trees

### Step 6: Model Evaluation
Each model is evaluated using:
- **Accuracy** — Overall correct predictions
- **Precision** — Quality of positive predictions
- **Recall** — Ability to detect positive cases
- **F1 Score** — Harmonic mean of precision and recall
- **Confusion Matrix** — Detailed prediction breakdown

### Step 7: Feature Importance
Random Forest's `feature_importances_` attribute is used to identify the most influential clinical features.

### Step 8: Hyperparameter Tuning
`RandomizedSearchCV` is used to optimize the Random Forest model's hyperparameters:
- `n_estimators`
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `bootstrap`

### Step 9: Model Serialization
The best performing model is saved as `models/best_random_forest.pkl` using Joblib for future inference.

---

## 📈 Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|----------|-----------|--------|----------|
| **Logistic Regression** | **80.33%** | ✅ High | ✅ High | ✅ High |
| **Decision Tree** | **80.33%** | ✅ High | ✅ High | ✅ High |
| **Random Forest** | **75.41%** | ⚠️ Moderate | ⚠️ Moderate | ⚠️ Moderate |

> **Note:** Logistic Regression and Decision Tree achieved the highest accuracy (80.33%). After hyperparameter tuning, Random Forest was selected for deployment due to its ensemble robustness and generalization capability.

---

## 🔍 Feature Importance

The Random Forest model identifies the following as the most influential features for heart disease prediction:

| Rank | Feature | Description | Importance |
|------|---------|-------------|------------|
| 1 | `cp` | Chest Pain Type | High |
| 2 | `thalach` | Maximum Heart Rate Achieved | High |
| 3 | `ca` | Number of Major Vessels | High |
| 4 | `oldpeak` | ST Depression (Exercise-Induced) | Moderate |
| 5 | `thal` | Thalassemia Type | Moderate |

### Key Insights
- **Chest Pain Type** is the strongest predictor — certain types (e.g., non-anginal pain) are strongly associated with heart disease.
- **Maximum Heart Rate** reflects cardiac fitness and is a critical clinical indicator.
- **Number of Major Vessels** visualized via fluoroscopy shows blockage severity.
- **Oldpeak** (ST depression) indicates exercise-induced myocardial ischemia.
- **Thalassemia** type correlates with blood disorders affecting heart function.

---

## 🔧 Hyperparameter Tuning

The Random Forest model is optimized using **RandomizedSearchCV** with the following parameter grid:

| Hyperparameter | Search Range |
|----------------|-------------|
| `n_estimators` | 50 – 500 |
| `max_depth` | 5 – 50 |
| `min_samples_split` | 2 – 20 |
| `min_samples_leaf` | 1 – 10 |
| `bootstrap` | `True` / `False` |

**Cross-validation:** 5-fold stratified CV ensures robust performance estimation.

---

## 🔮 Future Improvements

- [ ] **Deploy as REST API** using Flask or FastAPI
- [ ] **Build an interactive web dashboard** with Streamlit or Gradio
- [ ] **Add deep learning models** (Neural Networks, LSTM)
- [ ] **Integrate SMOTE** for handling class imbalance
- [ ] **Perform feature engineering** with domain-specific transformations
- [ ] **Add cross-validation strategies** (Stratified K-Fold, Leave-One-Out)
- [ ] **Implement model explainability** with SHAP or LIME
- [ ] **Dockerize** the application for reproducibility
- [ ] **Add CI/CD pipeline** for automated testing and deployment
- [ ] **Expand dataset** with additional clinical trials and real-world data

---

## 📸 Screenshots

### Correlation Heatmap

![Correlation Heatmap](outputs/plots/correlation_heatmap.png)

### Target Distribution

![Target Distribution](outputs/plots/target_distribution.png)

### Feature Distributions

![Histograms](outputs/plots/histograms.png)

![Pairplot](outputs/plots/pairplot.png)

### Box Plots

| Age | Cholesterol | Resting Blood Pressure |
|-----|-------------|------------------------|
| ![Age](outputs/plots/age_boxplot.png) | ![Cholesterol](outputs/plots/chol_boxplot.png) | ![Resting BP](outputs/plots/trestbps_boxplot.png) |

| Maximum Heart Rate | Oldpeak |
|--------------------|---------|
| ![Thalach](outputs/plots/thalach_boxplot.png) | ![Oldpeak](outputs/plots/oldpeak_boxplot.png) |

### Confusion Matrices

| Logistic Regression | Decision Tree | Random Forest |
|---------------------|---------------|---------------|
| ![LR Confusion Matrix](outputs/plots/logistic_regression_confusion_matrix.png) | ![DT Confusion Matrix](outputs/plots/decision_tree_confusion_matrix.png) | ![RF Confusion Matrix](outputs/plots/random_forest_confusion_matrix.png) |

### Feature Importance

![Feature Importance](outputs/plots/feature_importance.png)

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

```
MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 👤 Author

**Your Name**

- GitHub: [@devangshupandey2025-stack](https://github.com/devangshupandey2025-stack)
- LinkedIn: [Devangshu pandey](www.linkedin.com/in/devangshu-pandey-606611372)
- Email: devangshupandey84@gmail.com

---

<div align="center">

### ⭐ Star this repository if you found it helpful!

**Built with ❤️ using Python and Scikit-learn**

</div>
