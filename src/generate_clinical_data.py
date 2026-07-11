import os
import numpy as np
import pandas as pd

def generate_treatment_cohort(n_samples=5000, random_state=42):
    """
    Generates a domain-informed synthetic cohort for Wilson Disease Pharmacogenomics.
    Focuses on predicting Treatment Success (Zinc vs D-Penicillamine vs Trientine)
    based on baseline clinical presentation and genetics.
    """
    np.random.seed(random_state)
    
    # 1. Baseline Demographics
    age = np.clip(np.random.normal(loc=22, scale=10, size=n_samples), 5, 65).astype(int)
    gender = np.random.choice(['Male', 'Female'], size=n_samples)
    
    # 2. Genetics & Phenotype (The core of Pharmacogenomics)
    # Severe truncating mutations usually present earlier and with hepatic failure.
    # Missense mutations often present later with neurological symptoms.
    mutation_class = np.random.choice(['Truncating', 'Missense', 'Compound Heterozygous'], p=[0.2, 0.5, 0.3], size=n_samples)
    
    # Phenotype Assignment based on mutation
    phenotype_probs = {
        'Truncating': [0.7, 0.1, 0.2], # High Hepatic
        'Missense': [0.2, 0.6, 0.2],   # High Neurologic
        'Compound Heterozygous': [0.4, 0.4, 0.2] # Mixed
    }
    
    phenotype = []
    for mut in mutation_class:
        phenotype.append(np.random.choice(['Hepatic', 'Neurologic', 'Mixed'], p=phenotype_probs[mut]))
    phenotype = np.array(phenotype)
    
    # 3. Baseline Biomarkers
    baseline_free_copper = np.random.normal(loc=25, scale=10, size=n_samples)
    baseline_free_copper = np.clip(baseline_free_copper, 10, 100) # Toxic free copper > 15 is diagnostic usually
    
    baseline_urinary_copper = np.where(phenotype == 'Hepatic', 
                                       np.random.normal(200, 50, n_samples), 
                                       np.random.normal(120, 30, n_samples))
    baseline_urinary_copper = np.clip(baseline_urinary_copper, 40, 500)
    
    # Liver enzymes (higher in Hepatic phenotype)
    baseline_alt = np.where(phenotype == 'Hepatic', np.random.normal(120, 40, n_samples), np.random.normal(40, 15, n_samples))
    baseline_ast = np.where(phenotype == 'Hepatic', np.random.normal(100, 35, n_samples), np.random.normal(35, 12, n_samples))
    
    baseline_alt = np.clip(baseline_alt, 10, 500)
    baseline_ast = np.clip(baseline_ast, 10, 500)
    
    # Leipzig Score at diagnosis (usually >= 4 for confirmed WD)
    leipzig_score = np.clip(np.random.normal(loc=6, scale=1.5, size=n_samples), 4, 10).astype(int)
    
    # 4. Treatment Assignment
    # Clinical guideline: Chelators (Penicillamine/Trientine) for acute/symptomatic. Zinc for maintenance/neurologic.
    # We introduce some random assignment to allow the model to learn the counterfactuals.
    treatment_probs = {
        'Hepatic': [0.1, 0.6, 0.3], # Zinc, Penicillamine, Trientine
        'Neurologic': [0.6, 0.2, 0.2],
        'Mixed': [0.3, 0.4, 0.3]
    }
    
    assigned_therapy = []
    for pheno in phenotype:
        assigned_therapy.append(np.random.choice(['Zinc', 'D-Penicillamine', 'Trientine'], p=treatment_probs[pheno]))
    assigned_therapy = np.array(assigned_therapy)
    
    # Adherence to medication (1-10 scale). Zinc is usually better tolerated. D-Pen has side effects.
    adherence = np.where(assigned_therapy == 'Zinc', 
                         np.random.normal(8.5, 1.5, n_samples), 
                         np.random.normal(6.5, 2.0, n_samples))
    adherence = np.clip(adherence, 1, 10)
    
    # 5. Outcome Modeling (The "Ground Truth" Clinical Rules)
    # Treatment is successful (1) if copper drops AND no severe adverse effects.
    # - Zinc requires high adherence to work well. Works great for Neurologic. Fails often for acute Hepatic.
    # - D-Penicillamine works great for Hepatic, but causes neurological worsening in 20% of Neurologic patients.
    # - Trientine is a safer chelator but less potent than D-Pen.
    
    success_probability = np.zeros(n_samples)
    
    for i in range(n_samples):
        prob = 0.5 # base probability
        
        # Adherence is king
        prob += (adherence[i] - 5) * 0.05
        
        if assigned_therapy[i] == 'Zinc':
            if phenotype[i] == 'Neurologic': prob += 0.2
            if phenotype[i] == 'Hepatic' and baseline_urinary_copper[i] > 200: prob -= 0.3 # Not potent enough
            if mutation_class[i] == 'Truncating': prob -= 0.1 # Severe disease needs strong chelation
            
        elif assigned_therapy[i] == 'D-Penicillamine':
            if phenotype[i] == 'Hepatic': prob += 0.3
            if phenotype[i] == 'Neurologic': prob -= 0.3 # Risk of paradoxical worsening
            if baseline_free_copper[i] > 40: prob += 0.2 # Good for severe copper overload
            
        elif assigned_therapy[i] == 'Trientine':
            if phenotype[i] == 'Mixed': prob += 0.2
            if baseline_alt[i] > 200: prob += 0.1
            
        success_probability[i] = np.clip(prob, 0.05, 0.95)
    
    # 1 = Success (Copper normalized, clinically stable), 0 = Failure (Toxicity or Disease Progression)
    treatment_success = np.random.binomial(1, success_probability)
    
    # Construct DataFrame
    df = pd.DataFrame({
        'Age_at_Diagnosis': age,
        'Gender': gender,
        'Mutation_Class': mutation_class,
        'Clinical_Phenotype': phenotype,
        'Leipzig_Score': leipzig_score,
        'Baseline_Free_Copper_mcg_dL': baseline_free_copper,
        'Baseline_Urinary_Copper_mcg_24h': baseline_urinary_copper,
        'Baseline_ALT_U_L': baseline_alt,
        'Baseline_AST_U_L': baseline_ast,
        'Assigned_Therapy': assigned_therapy,
        'Medication_Adherence_Score': adherence,
        'Treatment_Success_12m': treatment_success
    })
    
    # Introduce missing values for realism
    df.loc[df.sample(frac=0.06, random_state=1).index, 'Baseline_Free_Copper_mcg_dL'] = np.nan
    df.loc[df.sample(frac=0.04, random_state=2).index, 'Baseline_Urinary_Copper_mcg_24h'] = np.nan
    
    return df

if __name__ == "__main__":
    data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    df = generate_treatment_cohort(n_samples=10000)
    
    output_path = os.path.join(data_dir, 'wd_treatment_cohort.csv')
    df.to_csv(output_path, index=False)
    print(f"Synthetic pharmacogenomics cohort generated at: {output_path}")
    print(df.head())
    print(f"\nOverall Treatment Success Rate: {df['Treatment_Success_12m'].mean():.2f}")
