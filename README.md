# Pharmacogenomics and Personalized Therapy Prediction in Wilson's Disease

## Overview
This repository contains an end-to-end **Personalized Medicine Machine Learning Pipeline** for predicting treatment success in confirmed Wilson's Disease patients. 

While many datasets focus on the *diagnosis* of Wilson's Disease, diagnosis is often confirmed via genetic testing or definitive biochemical assays. The true clinical challenge lies in **Disease Management**: predicting which therapy (Zinc vs. Chelators like D-Penicillamine or Trientine) will safely and effectively clear copper without causing paradoxical neurological worsening or severe hepatic side effects.

Because large-scale, longitudinal pharmacogenomics datasets for Wilson's Disease are highly restricted, this project utilizes a **domain-informed synthetic treatment cohort (10,000 patients)**. The dataset was engineered to model clinically plausible treatment interactions based on patient phenotype, baseline copper burden, and ATP7B mutation class.

## Key Objectives
- **Treatment Success Prediction (Classification):** Predicting the probability of clinical stabilization at 12 months based on the assigned therapy and baseline biomarkers.
- **Pharmacogenomic Feature Engineering:** Creating interaction flags (e.g., Neurologic Presentation + D-Penicillamine) and Copper Burden Indices.
- **Explainable AI (SHAP):** Unpacking the model to explain *why* a specific treatment is recommended for a specific patient, a crucial requirement for clinical decision support systems.

## Repository Structure
```
WilsonDisease_ML_Project/
├── data/                       # Synthetic treatment cohort data (10,000 rows)
├── models/                     # Saved trained classifiers (.pkl)
├── outputs/                    # Classification metrics (ROC curves, Confusion Matrices) and SHAP visuals
├── src/
│   ├── generate_clinical_data.py # Domain-grounded therapy outcome synthesizer
│   ├── preprocess.py           # scikit-learn ColumnTransformer pipeline
│   ├── feature_engineering.py  # Derived clinical features (Copper Burden Index, Therapy Risk Flags)
│   ├── evaluate.py             # Classification evaluation (ROC-AUC, F1-Score)
│   ├── explainability.py       # SHAP integration for treatment interaction
│   └── train.py                # Main training, GridSearchCV tuning, and evaluation script
├── README.md
└── requirements.txt
```

## Highlights
### 1. 100% Novel Clinical Task
Pivots from standard diagnostic classification to **Personalized Treatment Efficacy Prediction**. The model learns the complex, non-linear interactions between `Assigned_Therapy`, `Clinical_Phenotype`, and `Baseline_Free_Copper`.

### 2. Explainable AI (SHAP)
Integrates `shap` to crack open the "black box" of tree-based models, providing:
- Feature Importance (Summary Plot) showing the impact of the Assigned Therapy.
- Individual Patient Predictions (Waterfall Plots) showing how a patient's specific mutation class influenced their predicted treatment success.

## How to Run
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Generate the synthetic pharmacogenomics cohort:
   ```bash
   python src/generate_clinical_data.py
   ```
3. Run the training pipeline (trains classifiers, generates metrics and SHAP plots):
   ```bash
   python src/train.py
   ```

## Results
All output plots (ROC curves, Confusion Matrices, SHAP summary plots) and classification metrics are automatically saved to the `outputs/` directory for review.
