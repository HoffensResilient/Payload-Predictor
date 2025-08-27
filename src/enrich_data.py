# code for enrich_data.py
import pandas as pd
import numpy as np
import os
import sys

# Add the 'src' directory to the path to import data utilities
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_generation import generate_rocket_data
from enrich_data import enrich_real_data
from validate_data import validate_rocket_data

# --- CONFIGURATION DICTIONARY ---
# All file paths for data loading and saving are stored here.
CONFIG = {
    "REAL_DATA_PATH": '../data/real_launches.csv',
    "REAL_ENRICHED_DATA_PATH": '../data/real_launches_enriched.csv',
    # Note: 'synthetic' data path is managed in load_rocket_data()
    "ORBIT_DELTA_V": {
        'LEO': 7800,
        'GTO': 10000,
        'SSO': 7600,
        'MEO': 9200,
        'HEO': 10500
    },
    "STANDARD_GRAVITY": 9.81
}


def calculate_missing_values(df):
    """
    Calculate missing values using the rocket equation when possible.
    """
    g0 = CONFIG["STANDARD_GRAVITY"]  # standard gravity
    
    # Create a copy to avoid modifying the original
    enriched_df = df.copy()
    
    # Calculate missing delta_v values based on orbit type
    if 'target_orbit' in enriched_df.columns and 'delta_v' in enriched_df.columns:
        missing_dv = enriched_df['delta_v'].isnull()
        enriched_df.loc[missing_dv, 'delta_v'] = enriched_df.loc[missing_dv, 'target_orbit'].map(CONFIG["ORBIT_DELTA_V"])
    
    # Calculate missing payload mass using rocket equation
    if all(col in enriched_df.columns for col in ['propellant_mass_kg', 'structural_mass_kg', 'isp_seconds', 'delta_v']):
        missing_payload = enriched_df['payload_mass_kg'].isnull()
        if missing_payload.any():
            # Rocket equation: Δv = Isp * g0 * ln(m0/mf)
            # Rearranged to solve for payload mass:
            # payload_mass = (propellant_mass) / (exp(Δv/(Isp*g0)) - 1) - structural_mass
            
            subset = enriched_df[missing_payload]
            isp = subset['isp_seconds']
            delta_v = subset['delta_v']
            propellant = subset['propellant_mass_kg']
            structural = subset['structural_mass_kg']
            
            payload_mass = propellant / (np.exp(delta_v/(isp*g0)) - 1) - structural
            
            # Only keep reasonable values (e.g., positive and not excessively large)
            reasonable = (payload_mass > 0) & (payload_mass < propellant/2)
            enriched_df.loc[missing_payload & reasonable, 'payload_mass_kg'] = payload_mass[reasonable]
    
    return enriched_df

def enrich_real_data():
    """
    Load real data, calculate missing values, and save enriched version.
    """
    try:
        real_df = pd.read_csv(CONFIG['REAL_DATA_PATH'])
        print(f"Loaded {len(real_df)} real records.")
        
        # Calculate missing values
        enriched_df = calculate_missing_values(real_df)
        
        # Save enriched data
        enriched_df.to_csv(CONFIG['REAL_ENRICHED_DATA_PATH'], index=False)
        print(f"Saved {len(enriched_df)} enriched records.")
        
        return enriched_df
    except FileNotFoundError:
        print("No real data file found at the specified path.")
        return None

if __name__ == "__main__":
    enrich_real_data()
