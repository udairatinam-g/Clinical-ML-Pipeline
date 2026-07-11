import os
import numpy as np
import pandas as pd

def generate_wilson_disease_cohort(n_samples=1000, random_state=42):
    """
    Generates a domain-informed synthetic cohort for Wilson Disease.
    Models clinically plausible relationships among biomarkers.
    """
    np.random.seed(random_state)
    
    # 1. Base demographics
    age = np.random.normal(loc=25, scale=12, size=n_samples)
    age = np.clip(age, 5, 70).astype(int) # WD can be diagnosed at various ages, usually younger
    
    gender = np.random.choice(['Male', 'Female'], size=n_samples, p=[0.5, 0.5])
    
    # 2. Key Genetic/Biochemical Drivers (Simulated latent severity)
    # Let's say we have a latent 'genetic burden' that drives the severity
    genetic_burden = np.random.normal(loc=50, scale=20, size=n_samples)
    genetic_burden = np.clip(genetic_burden, 0, 100)
    
    # 3. Clinical Biomarkers with defined relationships
    # Low ceruloplasmin is a hallmark of WD (Normal is 20-35 mg/dL, WD is often < 10)
    # Higher genetic burden -> Lower ceruloplasmin
    ceruloplasmin = 25 - (genetic_burden / 5) + np.random.normal(0, 3, n_samples)
    ceruloplasmin = np.clip(ceruloplasmin, 1, 40)
    
    # High urinary copper is a hallmark (Normal < 40 mcg/24h, WD often > 100)
    # Lower ceruloplasmin and higher burden -> Higher urinary copper
    urinary_copper = 30 + (100 - ceruloplasmin) * 2.5 + (genetic_burden * 1.5) + np.random.normal(0, 20, n_samples)
    urinary_copper = np.clip(urinary_copper, 10, 500)
    
    # Liver damage (ALT, AST, Bilirubin)
    # Higher urinary copper -> more hepatic accumulation -> more liver damage
    alt = 20 + (urinary_copper / 5) + np.random.normal(0, 15, n_samples)
    ast = 18 + (urinary_copper / 5.5) + np.random.normal(0, 12, n_samples)
    bilirubin = 0.5 + (urinary_copper / 200) + np.random.normal(0, 0.3, n_samples)
    
    alt = np.clip(alt, 10, 300)
    ast = np.clip(ast, 10, 300)
    bilirubin = np.clip(bilirubin, 0.2, 10)
    
    # Kayser-Fleischer Rings (Ophthalmic sign, more common in neurological presentation)
    kf_rings_prob = 1 / (1 + np.exp(-(genetic_burden - 60) / 10))
    kf_rings = np.random.binomial(1, kf_rings_prob)
    kf_rings = np.array(['Present' if x == 1 else 'Absent' for x in kf_rings])
    
    # Neurological symptoms (more likely if KF rings are present and high copper)
    neuro_prob = 1 / (1 + np.exp(-(urinary_copper - 200) / 50))
    neurological_symptoms = np.random.binomial(1, neuro_prob)
    neurological_symptoms = np.array(['Yes' if x == 1 else 'No' for x in neurological_symptoms])
    
    # 4. Target Variables
    # Disease Severity (Continuous: 0 to 100)
    disease_severity = (
        (urinary_copper / 500) * 40 +
        ((30 - ceruloplasmin) / 30) * 20 +
        (alt / 300) * 20 +
        (np.where(kf_rings == 'Present', 1, 0) * 10) +
        (np.where(neurological_symptoms == 'Yes', 1, 0) * 10) +
        np.random.normal(0, 5, n_samples)
    )
    disease_severity = np.clip(disease_severity, 0, 100)
    
    # Construct DataFrame
    df = pd.DataFrame({
        'Age': age,
        'Gender': gender,
        'Ceruloplasmin_mg_dL': ceruloplasmin,
        'Urinary_Copper_mcg_24h': urinary_copper,
        'ALT_U_L': alt,
        'AST_U_L': ast,
        'Bilirubin_mg_dL': bilirubin,
        'Kayser_Fleischer_Rings': kf_rings,
        'Neurological_Symptoms': neurological_symptoms,
        'Disease_Severity': disease_severity
    })
    
    # 5. Introduce realistic missing values (MCAR / MAR)
    # 5% missing ceruloplasmin
    df.loc[df.sample(frac=0.05, random_state=1).index, 'Ceruloplasmin_mg_dL'] = np.nan
    # 8% missing urinary copper
    df.loc[df.sample(frac=0.08, random_state=2).index, 'Urinary_Copper_mcg_24h'] = np.nan
    # 3% missing bilirubin
    df.loc[df.sample(frac=0.03, random_state=3).index, 'Bilirubin_mg_dL'] = np.nan
    # 4% missing KF rings assessment
    df.loc[df.sample(frac=0.04, random_state=4).index, 'Kayser_Fleischer_Rings'] = np.nan
    
    return df

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    df = generate_wilson_disease_cohort(n_samples=1500)
    
    output_path = os.path.join(data_dir, 'wilson_disease_cohort.csv')
    df.to_csv(output_path, index=False)
    print(f"Synthetic cohort generated successfully at: {output_path}")
    print(df.head())
    print("\nMissing values summary:")
    print(df.isnull().sum())
