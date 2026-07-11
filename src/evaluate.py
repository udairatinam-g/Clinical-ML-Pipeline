import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import scipy.stats as stats

def evaluate_model(model_name, y_true, y_pred, output_dir):
    """
    Evaluates the model and generates error analysis plots.
    """
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    metrics = {
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2
    }
    
    # Generate Error Analysis Plots
    residuals = y_true - y_pred
    
    plt.figure(figsize=(18, 5))
    
    # 1. Actual vs Predicted
    plt.subplot(1, 3, 1)
    plt.scatter(y_true, y_pred, alpha=0.5, color='b')
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Actual Disease Severity')
    plt.ylabel('Predicted Disease Severity')
    plt.title(f'{model_name} - Actual vs Predicted')
    
    # 2. Residuals Plot
    plt.subplot(1, 3, 2)
    plt.scatter(y_pred, residuals, alpha=0.5, color='g')
    plt.axhline(0, color='r', linestyle='--', lw=2)
    plt.xlabel('Predicted Disease Severity')
    plt.ylabel('Residuals')
    plt.title(f'{model_name} - Residual Plot')
    
    # 3. QQ Plot
    plt.subplot(1, 3, 3)
    stats.probplot(residuals, dist="norm", plot=plt)
    plt.title(f'{model_name} - QQ Plot of Residuals')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'{model_name.replace(" ", "_").lower()}_error_analysis.png')
    plt.savefig(plot_path)
    plt.close()
    
    return metrics

def plot_model_comparison(results_df, output_dir):
    """
    Plots comparison of different models.
    """
    plt.figure(figsize=(10, 6))
    
    results_df = results_df.sort_values(by='R2', ascending=False)
    
    sns.barplot(x='Model', y='R2', data=results_df, palette='viridis')
    plt.title('Model Comparison - R² Score')
    plt.ylabel('R² Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, 'model_comparison.png')
    plt.savefig(plot_path)
    plt.close()
