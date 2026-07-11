import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Creates derived clinical features for Wilson Disease severity prediction.
    """
    df = df.copy()
    
    # 1. Ratios
    # Free copper (non-ceruloplasmin bound) is the toxic form. 
    # A proxy can be estimated, or we just look at the ratio of Urinary Copper to Ceruloplasmin.
    df['Copper_Ceruloplasmin_Ratio'] = df['Urinary_Copper_mcg_24h'] / (df['Ceruloplasmin_mg_dL'] + 1e-5)
    
    # De Ritis Ratio (AST/ALT) - useful for identifying advanced liver disease/cirrhosis
    df['AST_ALT_Ratio'] = df['AST_U_L'] / (df['ALT_U_L'] + 1e-5)
    
    # 2. Risk Scores
    # Hepatic Risk Score based on ALT, AST, Bilirubin
    # Normalizing approximately based on typical ranges
    df['Hepatic_Risk_Score'] = (df['ALT_U_L'] / 40) + (df['AST_U_L'] / 40) + (df['Bilirubin_mg_dL'] / 1.2)
    
    # 3. Clinical Risk Categories
    # Define Low, Medium, High risk based on Severity
    # We create this for classification tasks or stratified evaluation later if needed, 
    # but we are predicting the continuous severity score.
    # We can also create a target category.
    conditions = [
        (df['Disease_Severity'] < 30),
        (df['Disease_Severity'] >= 30) & (df['Disease_Severity'] < 60),
        (df['Disease_Severity'] >= 60)
    ]
    choices = ['Low Risk', 'Medium Risk', 'High Risk']
    df['Risk_Category'] = np.select(conditions, choices, default='Unknown')
    
    return df
