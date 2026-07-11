import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
import lightgbm as lgb
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

from preprocess import get_preprocessor
from feature_engineering import engineer_features
from evaluate import evaluate_model, plot_model_comparison
from explainability import generate_shap_explanations

def main():
    base_dir = os.path.dirname(os.path.dirname(__file__))
    data_path = os.path.join(base_dir, 'data', 'wilson_disease_cohort.csv')
    models_dir = os.path.join(base_dir, 'models')
    outputs_dir = os.path.join(base_dir, 'outputs')
    
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(outputs_dir, exist_ok=True)
    
    print("Loading data...")
    if not os.path.exists(data_path):
        print("Data not found. Run generate_clinical_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    
    print("Applying feature engineering...")
    df = engineer_features(df)
    
    # Define features and target
    target = 'Disease_Severity'
    # Exclude non-predictive or target-derived columns
    exclude_cols = [target, 'Risk_Category']
    features = [col for col in df.columns if col not in exclude_cols]
    
    X = df[features]
    y = df[target]
    
    # Identify numeric and categorical columns
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    print("Numeric features:", numeric_features)
    print("Categorical features:", categorical_features)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    preprocessor = get_preprocessor(numeric_features, categorical_features)
    
    # Define models for comparison
    models = {
        'Linear Regression': {
            'model': LinearRegression(),
            'params': {}
        },
        'Random Forest': {
            'model': RandomForestRegressor(random_state=42),
            'params': {
                'regressor__n_estimators': [50, 100],
                'regressor__max_depth': [None, 10, 20],
                'regressor__min_samples_split': [2, 5]
            }
        },
        'Gradient Boosting': {
            'model': GradientBoostingRegressor(random_state=42),
            'params': {
                'regressor__n_estimators': [50, 100],
                'regressor__learning_rate': [0.05, 0.1],
                'regressor__max_depth': [3, 5]
            }
        },
        'XGBoost': {
            'model': xgb.XGBRegressor(random_state=42, objective='reg:squarederror'),
            'params': {
                'regressor__n_estimators': [50, 100],
                'regressor__learning_rate': [0.05, 0.1],
                'regressor__max_depth': [3, 5]
            }
        },
        'LightGBM': {
            'model': lgb.LGBMRegressor(random_state=42, verbose=-1),
            'params': {
                'regressor__n_estimators': [50, 100],
                'regressor__learning_rate': [0.05, 0.1],
                'regressor__num_leaves': [31, 50]
            }
        }
    }
    
    results = []
    best_model = None
    best_r2 = -float('inf')
    best_model_name = ""
    
    print("\nTraining and evaluating models with 5-Fold Cross Validation...")
    
    for name, config in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                                   ('regressor', config['model'])])
        
        # GridSearchCV for hyperparameter tuning
        if config['params']:
            grid = GridSearchCV(pipeline, config['params'], cv=5, scoring='r2', n_jobs=-1)
            grid.fit(X_train, y_train)
            best_pipeline = grid.best_estimator_
            print(f"  Best params: {grid.best_params_}")
        else:
            best_pipeline = pipeline
            best_pipeline.fit(X_train, y_train)
            
        y_pred = best_pipeline.predict(X_test)
        
        metrics = evaluate_model(name, y_test, y_pred, outputs_dir)
        
        results.append({
            'Model': name,
            'RMSE': metrics['RMSE'],
            'MAE': metrics['MAE'],
            'R2': metrics['R2']
        })
        
        # Save model
        joblib.dump(best_pipeline, os.path.join(models_dir, f"{name.replace(' ', '_').lower()}.pkl"))
        
        if metrics['R2'] > best_r2:
            best_r2 = metrics['R2']
            best_model = best_pipeline
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with R2 = {best_r2:.4f}")
    
    # Save results summary
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(outputs_dir, 'metrics.csv'), index=False)
    plot_model_comparison(results_df, outputs_dir)
    print(results_df)
    
    # SHAP Explainability on Best Tree Model
    print("\nGenerating SHAP explanations for best tree model...")
    try:
        # Find the best tree-based model
        tree_models = ['Random Forest', 'Gradient Boosting', 'XGBoost', 'LightGBM']
        best_tree_name = max([r for r in results if r['Model'] in tree_models], key=lambda x: x['R2'])['Model']
        print(f"Selected {best_tree_name} for SHAP explainability.")
        
        # Load best tree model
        best_tree_pipeline = joblib.load(os.path.join(models_dir, f"{best_tree_name.replace(' ', '_').lower()}.pkl"))
        
        # We need the transformed feature names
        cat_encoder = best_tree_pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot']
        cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
        all_feature_names = numeric_features + list(cat_feature_names)
        
        # Transform X_test to pass to SHAP (using the fitted preprocessor)
        X_test_transformed = best_tree_pipeline.named_steps['preprocessor'].transform(X_test)
        
        # Get the actual regressor
        regressor = best_tree_pipeline.named_steps['regressor']
        
        generate_shap_explanations(regressor, X_test_transformed, all_feature_names, outputs_dir)
    except Exception as e:
         print(f"Could not generate SHAP values: {e}")
         
    print("\nPipeline execution completed successfully!")

if __name__ == "__main__":
    main()
