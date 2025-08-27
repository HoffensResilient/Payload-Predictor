# code for data_utils.py
import pandas as pd
import numpy as np
import os

# --- CONFIGURATION DICTIONARY ---
# All adjustable parameters for data validation are stored here.
CONFIG = {
    # File paths for data validation
    "SYNTHETIC_DATA_PATH": '../data/generated_launches.csv',
    "REAL_DATA_PATH": '../data/real_launches.csv',
    "OUTPUT_DIRECTORY": '../data/',
    
    # Validation parameters
    "ISP_MIN": 200,
    "ISP_MAX": 500,
    "DV_TOLERANCE": 1000,
    "ORBIT_DELTA_V": {
        'LEO': 7800,
        'GTO': 10000,
        'SSO': 7600,
        'MEO': 9200,
        'HEO': 10500
    },
    "CONSTANTS": {
        "standard_gravity_ms2": 9.81
    }
}


def validate_rocket_data(df, data_source='unknown'):
    """
    Validate rocket data for consistency and physical plausibility
    """
    print(f"Validating {data_source} data ({len(df)} records)...")
    
    # Check for missing values
    missing_values = df.isnull().sum()
    if missing_values.any():
        print("Missing values detected:")
        for col, count in missing_values.items():
            if count > 0:
                print(f"  {col}: {count} missing values")
    
    # Check for physically impossible values
    issues = []
    
    # Propellant mass should be positive and reasonable
    if 'propellant_mass_kg' in df.columns:
        invalid_propellant = df[df['propellant_mass_kg'] <= 0]
        if len(invalid_propellant) > 0:
            issues.append(f"{len(invalid_propellant)} records with invalid propellant mass")
    
    # ISP should be between reasonable bounds (200-500 seconds)
    if 'isp_seconds' in df.columns:
        invalid_isp = df[(df['isp_seconds'] < CONFIG["ISP_MIN"]) | (df['isp_seconds'] > CONFIG["ISP_MAX"])]
        if len(invalid_isp) > 0:
            issues.append(f"{len(invalid_isp)} records with unrealistic ISP values")
    
    # Payload mass should be positive
    if 'payload_mass_kg' in df.columns:
        invalid_payload = df[df['payload_mass_kg'] <= 0]
        if len(invalid_payload) > 0:
            issues.append(f"{len(invalid_payload)} records with invalid payload mass")
    
    # Delta-V should match orbit type
    if 'target_orbit' in df.columns and 'delta_v' in df.columns:
        for orbit, expected_dv in CONFIG["ORBIT_DELTA_V"].items():
            orbit_data = df[df['target_orbit'] == orbit]
            if len(orbit_data) > 0:
                avg_dv = orbit_data['delta_v'].mean()
                if abs(avg_dv - expected_dv) > CONFIG["DV_TOLERANCE"]:  # Allow some tolerance
                    issues.append(f"Delta-V for {orbit} orbits ({avg_dv:.0f}) differs significantly from expected ({expected_dv})")
    
    if issues:
        print("Validation issues found:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("No validation issues found")
    
    return issues


def calculate_missing_values(df):
    """
    Calculate missing values using the rocket equation when possible
    """
    g0 = CONFIG["CONSTANTS"]["standard_gravity_ms2"]
    
    # Create a copy to avoid modifying the original
    enriched_df = df.copy()
    
    # Calculate missing delta_v values based on orbit type
    if 'target_orbit' in enriched_df.columns and 'delta_v' in enriched_df.columns:
        missing_dv = enriched_df['delta_v'].isnull()
        enriched_df.loc[missing_dv, 'delta_v'] = enriched_df.loc[missing_dv, 'target_orbit'].map(CONFIG["ORBIT_DELTA_V"])
    
    # Calculate missing payload mass using rocket equation
    if 'payload_mass_kg' in enriched_df.columns:
        if all(col in enriched_df.columns for col in ['propellant_mass_kg', 'structural_mass_kg', 'isp_seconds', 'delta_v']):
            missing_payload = enriched_df['payload_mass_kg'].isnull()
            if missing_payload.any():
                subset = enriched_df[missing_payload]
                isp = subset['isp_seconds']
                delta_v = subset['delta_v']
                propellant = subset['propellant_mass_kg']
                structural = subset['structural_mass_kg']
                
                payload_mass = propellant / (np.exp(delta_v/(isp*g0)) - 1) - structural
                
                # Only keep reasonable values
                reasonable = (payload_mass > 0) & (payload_mass < propellant/2)
                enriched_df.loc[missing_payload & reasonable, 'payload_mass_kg'] = payload_mass[reasonable]
    
    return enriched_df

def enrich_real_data(real_data_path):
    """
    Load real data, calculate missing values, and return enriched version
    """
    try:
        # Ensure the directory exists before attempting to load
        os.makedirs(CONFIG["OUTPUT_DIRECTORY"], exist_ok=True)
        print(f"Ensured directory exists: {CONFIG['OUTPUT_DIRECTORY']}")
        
        real_df = pd.read_csv(real_data_path)
        print(f"Loaded {len(real_df)} real records")
        
        # Calculate missing values
        enriched_df = calculate_missing_values(real_df)
        
        return enriched_df
    except FileNotFoundError:
        print("No real data file found")
        return None

def load_rocket_data(real_data_path, synthetic_data_path):
    """
    Load rocket data from multiple sources, prioritizing real data when available
    """
    datasets = []
    
    # Try to load and enrich real data
    if os.path.exists(real_data_path):
        enriched_real_data = enrich_real_data(real_data_path)
        if enriched_real_data is not None:
            enriched_real_data['data_source'] = 'real'
            datasets.append(enriched_real_data)
            print(f"Loaded and enriched {len(enriched_real_data)} real rocket launch records")
    
    # Always load synthetic data (for training)
    if os.path.exists(synthetic_data_path):
        synthetic_data = pd.read_csv(synthetic_data_path)
        synthetic_data['data_source'] = 'synthetic'
        datasets.append(synthetic_data)
        print(f"Loaded {len(synthetic_data)} synthetic rocket launch records")
    else:
        # Generate synthetic data if it doesn't exist
        from data_generation import generate_rocket_data
        synthetic_data = generate_rocket_data(5000)
        synthetic_data['data_source'] = 'synthetic'
        synthetic_data.to_csv(synthetic_data_path, index=False)
        datasets.append(synthetic_data)
        print(f"Generated and loaded {len(synthetic_data)} synthetic rocket launch records")
    
    # Combine all datasets
    if datasets:
        combined_data = pd.concat(datasets, ignore_index=True)
        
        # Validate the combined data
        validate_rocket_data(combined_data, 'combined')
        
        print(f"Total dataset size: {len(combined_data)} records")
        return combined_data
    else:
        raise ValueError("No data available for training")
