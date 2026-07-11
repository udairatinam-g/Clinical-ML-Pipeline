# Wilson Disease Clinical Prediction Pipeline

## Overview
This repository contains an **end-to-end clinical machine learning pipeline for Wilson Disease severity prediction using a clinically informed synthetic dataset**.

Wilson Disease is a rare genetic disorder characterized by copper accumulation. Due to the scarcity and privacy restrictions of publicly available, patient-level clinical datasets, this project utilizes a **domain-informed synthetic cohort**. The dataset was generated based on published diagnostic criteria (e.g., Leipzig Score) to model clinically plausible relationships among biomarkers such as serum ceruloplasmin, urinary copper excretion, liver function tests, and neurological findings. 

The objective of this project is to develop and evaluate a reproducible machine learning pipeline while demonstrating advanced ML engineering skills, including:
- Realistic clinical feature engineering
- Robust data preprocessing and imputation
- Hyperparameter optimization with Cross-Validation
- Explainable AI (SHAP) for model interpretability

## Repository Structure
```
WilsonDiseasePrediction/
├── data/                       # Synthetic clinical cohort data
├── models/                     # Saved trained models (.pkl)
├── notebooks/                  # EDA and experimentation notebooks
├── outputs/                    # Generated plots, SHAP visuals, and metrics
├── src/
│   ├── generate_clinical_data.py # Domain-grounded data synthesizer
│   ├── preprocess.py           # scikit-learn ColumnTransformer pipeline
│   ├── feature_engineering.py  # Derived clinical features (ratios, risk scores)
│   ├── evaluate.py             # Evaluation metrics and error analysis
│   ├── explainability.py       # SHAP integration
│   └── train.py                # Main training and hyperparameter tuning script
├── README.md
└── requirements.txt
```

## Highlights

### 1. Domain-Grounded Synthetic Cohort
Instead of using purely random noise, the dataset models real physiological relationships:
- Low Ceruloplasmin -> Higher Free Copper -> Higher Urinary Copper
- Higher Urinary Copper -> Increased Hepatic Damage (elevated AST/ALT)
- Increased Hepatic/Neurologic involvement -> Higher Disease Severity Score

### 2. Robust Preprocessing
Real healthcare data is messy. This pipeline handles missing values using a `ColumnTransformer` combined with `SimpleImputer` (median for numeric, most frequent for categorical), and standardizes numerical features.

### 3. Feature Engineering
Engineered predictive features to aid model learning, such as:
- **Copper-Ceruloplasmin Ratio**
- **De Ritis Ratio (AST/ALT)**
- **Hepatic Risk Score**

### 4. Hyperparameter Tuning & Cross-Validation
Compares multiple models (Linear Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM) using `GridSearchCV` with 5-Fold Cross Validation.

### 5. Explainable AI (SHAP)
Integrates `shap` to crack open the "black box" of tree-based models, providing:
- Feature Importance (Summary Plot)
- Individual Patient Predictions (Waterfall and Force Plots)

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate the synthetic clinical cohort:
   ```bash
   python src/generate_clinical_data.py
   ```
3. Run the training pipeline (trains models, generates metrics and plots):
   ```bash
   python src/train.py
   ```

## Results
All output plots (learning curves, SHAP summary plots, error analysis) and evaluation metrics are automatically saved to the `outputs/` directory for review.
