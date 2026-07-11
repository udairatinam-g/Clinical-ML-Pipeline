import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

def evaluate_classification_model(model_name, y_true, y_pred, y_pred_proba, output_dir):
    """
    Evaluates the classification model and generates analysis plots.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_proba) if y_pred_proba is not None else np.nan
    
    metrics = {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1_Score': f1,
        'ROC_AUC': auc
    }
    
    plt.figure(figsize=(12, 5))
    
    # 1. Confusion Matrix
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'{model_name} - Confusion Matrix')
    
    # 2. ROC Curve
    plt.subplot(1, 2, 2)
    if y_pred_proba is not None:
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(f'{model_name} - ROC Curve')
        plt.legend(loc="lower right")
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, f'{model_name.replace(" ", "_").lower()}_evaluation.png')
    plt.savefig(plot_path)
    plt.close()
    
    return metrics

def plot_model_comparison(results_df, output_dir):
    """
    Plots comparison of different models on ROC-AUC.
    """
    plt.figure(figsize=(10, 6))
    
    if 'ROC_AUC' in results_df.columns:
        results_df = results_df.sort_values(by='ROC_AUC', ascending=False)
        sns.barplot(x='Model', y='ROC_AUC', data=results_df, palette='viridis')
        plt.title('Model Comparison - ROC AUC Score')
        plt.ylabel('ROC AUC Score')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, 'model_comparison.png')
        plt.savefig(plot_path)
        plt.close()
