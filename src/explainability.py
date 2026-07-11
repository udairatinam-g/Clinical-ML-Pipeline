import os
import shap
import matplotlib.pyplot as plt
import numpy as np

def generate_shap_explanations(model, X_transformed, feature_names, output_dir):
    """
    Generates and saves SHAP explanation plots (Summary, Beeswarm, Waterfall, Force).
    Note: SHAP expects the base estimator for Tree explainers, not the full pipeline.
    """
    
    # Check if the model is tree-based (Random Forest, XGBoost, etc.)
    # We use TreeExplainer for tree-based models, and KernelExplainer otherwise, but we'll focus on Tree here
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X_transformed)
        
        # 1. Summary Plot (Bar)
        plt.figure()
        shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_summary_bar.png'), bbox_inches='tight')
        plt.close()
        
        # 2. Beeswarm Plot
        plt.figure()
        shap.plots.beeswarm(shap_values, show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_beeswarm.png'), bbox_inches='tight')
        plt.close()
        
        # 3. Waterfall plot for the first patient
        plt.figure()
        shap.plots.waterfall(shap_values[0], show=False)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'shap_waterfall_patient_0.png'), bbox_inches='tight')
        plt.close()
        
        # 4. Force plot for the first patient (Saved as HTML or image if matplotlib backend allows)
        # Note: shap.plots.force natively works well in jupyter, we save it as html.
        shap.plots.force(shap_values[0], matplotlib=False, show=False)
        html_str = f"<head>{shap.getjs()}</head><body>{shap.plots.force(shap_values[0]).html()}</body>"
        with open(os.path.join(output_dir, 'shap_force_patient_0.html'), 'w', encoding='utf-8') as f:
            f.write(html_str)
            
        print("SHAP plots generated and saved successfully.")
        
    except Exception as e:
        print(f"Error generating SHAP plots: {e}")
