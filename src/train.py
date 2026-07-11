import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb
import lightgbm as lgb
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

from preprocess import get_preprocessor
from feature_engineering import engineer_features
from evaluate import evaluate_classification_model, plot_model_comparison
from explainability import generate_shap_explanations

def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'wd_treatment_cohort.csv')
    models_dir = os.path.join(base_dir, 'models')
    outputs_dir = os.path.join(base_dir, 'outputs')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    print("Loading pharmacogenomics treatment data...")
    if not os.path.exists(data_path):
        print("Data not found. Run generate_clinical_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    
    print("Applying treatment-focused feature engineering...")
    df = engineer_features(df)
    
    # Define features and target
    target = 'Treatment_Success_12m'
    features = [col for col in df.columns if col != target]
    
    X = df[features]
    y = df[target]
    
    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    print("Numeric features:", numeric_features)
    print("Categorical features:", categorical_features)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    preprocessor = get_preprocessor(numeric_features, categorical_features)
    
    # Define Classification models
    models = {
        'Logistic Regression': {
            'model': LogisticRegression(max_iter=1000),
            'params': {}
        },
        'Random Forest': {
            'model': RandomForestClassifier(random_state=42),
            'params': {
                'classifier__n_estimators': [50, 100],
                'classifier__max_depth': [10, 20],
                'classifier__min_samples_split': [5]
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingClassifier(random_state=42),
            'params': {
                'classifier__n_estimators': [50, 100],
                'classifier__learning_rate': [0.05, 0.1],
                'classifier__max_depth': [3, 5]
            }
        },
        'XGBoost': {
            'model': xgb.XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
            'params': {
                'classifier__n_estimators': [50, 100],
                'classifier__learning_rate': [0.05, 0.1],
                'classifier__max_depth': [3, 5]
            }
        },
        'LightGBM': {
            'model': lgb.LGBMClassifier(random_state=42, verbose=-1),
            'params': {
                'classifier__n_estimators': [50, 100],
                'classifier__learning_rate': [0.05, 0.1],
                'classifier__num_leaves': [31, 50]
            }
        }
    }
    
    results = []
    
    print("\nTraining and evaluating models with 5-Fold Cross Validation...")
    
    for name, config in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('classifier', config['model'])])
        
        if config['params']:
            grid = GridSearchCV(pipeline, config['params'], cv=5, scoring='roc_auc', n_jobs=-1)
            grid.fit(X_train, y_train)
            best_pipeline = grid.best_estimator_
            print(f"  Best params: {grid.best_params_}")
        else:
            best_pipeline = pipeline
            best_pipeline.fit(X_train, y_train)
            
        y_pred = best_pipeline.predict(X_test)
        y_pred_proba = best_pipeline.predict_proba(X_test)[:, 1] if hasattr(best_pipeline, "predict_proba") else None
        
        metrics = evaluate_classification_model(name, y_test, y_pred, y_pred_proba, outputs_dir)
        
        results.append({
            'Model': name,
            **metrics
        })
        
        # Save model
        joblib.dump(best_pipeline, os.path.join(models_dir, f"{name.replace(' ', '_').lower()}.pkl"))
        
    # Save results summary
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(outputs_dir, 'classification_metrics.csv'), index=False)
    plot_model_comparison(results_df, outputs_dir)
    print("\nModel Performance:")
    print(results_df[['Model', 'Accuracy', 'ROC_AUC', 'F1_Score']])
    
    # SHAP Explainability on Best Tree Model
    print("\nGenerating SHAP explanations for best tree model...")
    try:
        tree_models = ['Random Forest', 'Gradient Boosting', 'XGBoost', 'LightGBM']
        best_tree_name = max([r for r in results if r['Model'] in tree_models], key=lambda x: x['ROC_AUC'])['Model']
        print(f"Selected {best_tree_name} for SHAP explainability.")
        
        best_tree_pipeline = joblib.load(os.path.join(models_dir, f"{best_tree_name.replace(' ', '_').lower()}.pkl"))
        
        cat_encoder = best_tree_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
        all_feature_names = numeric_features + list(cat_feature_names)
        
        X_test_transformed = best_tree_pipeline.named_steps['preprocessor'].transform(X_test)
        classifier = best_tree_pipeline.named_steps['classifier']
        
        generate_shap_explanations(classifier, X_test_transformed, all_feature_names, outputs_dir)
    except Exception as e:
         print(f"Could not generate SHAP values: {e}")
         
    print("\nPharmacogenomics Pipeline execution completed successfully!")

if __name__ == "__main__":
    main()
