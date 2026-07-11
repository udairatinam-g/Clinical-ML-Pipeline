import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Creates derived clinical features specifically for Treatment Outcome prediction.
    """
    df = df.copy()
    
    # 1. AST/ALT Ratio (De Ritis Ratio) - High ratio (>1) indicates advanced fibrosis/cirrhosis
    # Patients with advanced fibrosis might respond differently to medications.
    df['AST_ALT_Ratio'] = df['Baseline_AST_U_L'] / (df['Baseline_ALT_U_L'] + 1e-5)
    
    # 2. Copper Burden Index
    # A combined metric of blood and urinary copper overload
    # Fill NA temporarily just for the ratio to avoid cascade of NAs, pipeline will properly impute later
    urinary_tmp = df['Baseline_Urinary_Copper_mcg_24h'].fillna(df['Baseline_Urinary_Copper_mcg_24h'].median())
    free_tmp = df['Baseline_Free_Copper_mcg_dL'].fillna(df['Baseline_Free_Copper_mcg_dL'].median())
    
    df['Copper_Burden_Index'] = (urinary_tmp / 100) * (free_tmp / 10)
    
    # 3. Therapy Risk Interaction Flags
    # Creating explicit boolean flags to help the model catch known clinical contraindications
    # Example: D-Penicillamine is risky for purely neurologic presentation
    df['High_Risk_Neurologic_DPen'] = np.where(
        (df['Clinical_Phenotype'] == 'Neurologic') & (df['Assigned_Therapy'] == 'D-Penicillamine'), 1, 0
    )
    
    # Example: Zinc might be insufficient for severe hepatic presentation
    df['Insufficient_Zinc_Hepatic'] = np.where(
        (df['Clinical_Phenotype'] == 'Hepatic') & (df['Assigned_Therapy'] == 'Zinc') & (df['Copper_Burden_Index'] > 5), 1, 0
    )
    
    return df
