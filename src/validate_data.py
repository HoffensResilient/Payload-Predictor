# code for validate_data.py
import pandas as pd
import numpy as np
import os

# --- CONFIGURATION DICTIONARY ---
# All adjustable parameters for data validation are stored here.
CONFIG = {
    # File paths for data validation
    "SYNTHETIC_DATA_PATH": '../data/generated_launches.csv',
    "REAL_DATA_PATH": '../data/real_launches.csv',
    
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
    }
}


def validate_rocket_data(df, data_source='unknown'):
    """
    Validate rocket data for consistency and physical plausibility.
    
    Args:
        df (pd.DataFrame): The DataFrame to validate.
        data_source (str): A string identifying the source of the data (e.g., 'synthetic', 'real').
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
            issues.append(f"{len(invalid_propellant)} records with invalid propellant mass.")
    
    # ISP should be between reasonable bounds (200-500 seconds)
    if 'isp_seconds' in df.columns:
        invalid_isp = df[(df['isp_seconds'] < CONFIG["ISP_MIN"]) | (df['isp_seconds'] > CONFIG["ISP_MAX"])]
        if len(invalid_isp) > 0:
            issues.append(f"{len(invalid_isp)} records with unrealistic ISP values.")
    
    # Payload mass should be positive
    if 'payload_mass_kg' in df.columns:
        invalid_payload = df[df['payload_mass_kg'] <= 0]
        if len(invalid_payload) > 0:
            issues.append(f"{len(invalid_payload)} records with invalid payload mass.")
    
    # Delta-V should match orbit type
    if 'target_orbit' in df.columns and 'delta_v' in df.columns:
        for orbit, expected_dv in CONFIG["ORBIT_DELTA_V"].items():
            orbit_data = df[df['target_orbit'] == orbit]
            if len(orbit_data) > 0:
                avg_dv = orbit_data['delta_v'].mean()
                if abs(avg_dv - expected_dv) > CONFIG["DV_TOLERANCE"]:
                    issues.append(f"Delta-V for {orbit} orbits ({avg_dv:.0f}) differs significantly from expected ({expected_dv}).")
    
    if issues:
        print("Validation issues found:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("No validation issues found.")
    
    return issues

if __name__ == "__main__":
    # Validate synthetic data
    if os.path.exists(CONFIG["SYNTHETIC_DATA_PATH"]):
        synthetic_df = pd.read_csv(CONFIG["SYNTHETIC_DATA_PATH"])
        validate_rocket_data(synthetic_df, 'synthetic')
    
    # Validate real data if it exists
    if os.path.exists(CONFIG["REAL_DATA_PATH"]):
        real_df = pd.read_csv(CONFIG["REAL_DATA_PATH"])
        validate_rocket_data(real_df, 'real')
