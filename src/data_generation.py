# code for data_generation.py
import numpy as np
import pandas as pd
import random
import os

# --- CONFIGURATION DICTIONARY ---
# All adjustable parameters for the data generation process are stored here.
# This makes the script easier to read and modify.
CONFIG = {
    "NUM_SAMPLES": 5000,
    "RANDOM_SEED": 42,
    "PARAMETERS": {
        "propellant_mass_range_kg": (50000, 3000000),
        "structural_mass_range_kg": (5000, 150000),
        "isp_range_seconds": (250, 380),
    },
    "ORBITS": {
        "orbit_types": ['LEO', 'GTO', 'SSO', 'MEO', 'HEO'],
        "orbit_delta_v_ms": {
            'LEO': 7800,  # Low Earth Orbit
            'GTO': 10000, # Geostationary Transfer Orbit
            'SSO': 7600,  # Sun-Synchronous Orbit
            'MEO': 9200,  # Medium Earth Orbit
            'HEO': 10500, # Highly Elliptical Orbit
        },
    },
    "CONSTANTS": {
        "standard_gravity_ms2": 9.81
    },
    # The output file path. The script will now create the directory automatically.
    "OUTPUT_FILE": 'data/generated_launches.csv'
}


def generate_rocket_data(num_samples):
    """
    Generate synthetic rocket launch data using the Tsiolkovsky rocket equation.

    Args:
        num_samples (int): The number of data points to generate.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the generated data.
    """
    # Use a fixed seed for reproducibility, as defined in the config
    np.random.seed(CONFIG["RANDOM_SEED"])
    
    # Define parameter ranges and constants from the CONFIG dictionary
    propellant_mass_range = CONFIG["PARAMETERS"]["propellant_mass_range_kg"]
    structural_mass_range = CONFIG["PARAMETERS"]["structural_mass_range_kg"]
    isp_range = CONFIG["PARAMETERS"]["isp_range_seconds"]
    orbit_types = CONFIG["ORBITS"]["orbit_types"]
    orbit_delta_v = CONFIG["ORBITS"]["orbit_delta_v_ms"]
    g0 = CONFIG["CONSTANTS"]["standard_gravity_ms2"]

    data = []
    
    for _ in range(num_samples):
        # Generate random parameters
        propellant_mass = np.random.uniform(*propellant_mass_range)
        structural_mass = np.random.uniform(*structural_mass_range)
        isp = np.random.uniform(*isp_range)
        orbit = random.choice(orbit_types)
        delta_v = orbit_delta_v[orbit]
        
        # Calculate payload mass using the rocket equation
        # payload_mass = (propellant_mass) / (exp(Δv/(Isp*g0)) - 1) - structural_mass
        
        try:
            payload_mass = (propellant_mass) / (np.exp(delta_v/(isp*g0)) - 1) - structural_mass
            
            # Ensure payload mass is positive and reasonable
            if payload_mass > 0 and payload_mass < propellant_mass/2:
                data.append({
                    'propellant_mass_kg': propellant_mass,
                    'structural_mass_kg': structural_mass,
                    'isp_seconds': isp,
                    'target_orbit': orbit,
                    'delta_v': delta_v,
                    'payload_mass_kg': payload_mass
                })
        except:
            continue
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # Get the directory path from the output file path
    output_directory = os.path.dirname(CONFIG["OUTPUT_FILE"])

    # Check if the directory exists, and create it if it doesn't
    # The 'exist_ok=True' argument prevents an error if the directory already exists.
    if output_directory:
        os.makedirs(output_directory, exist_ok=True)
        print(f"Ensured directory exists: {output_directory}")

    # Generate the dataset using the number of samples from the config
    df = generate_rocket_data(CONFIG["NUM_SAMPLES"])

    # Save the dataset to the file path defined in the config
    df.to_csv(CONFIG["OUTPUT_FILE"], index=False)
    
    print(f"Generated {len(df)} rocket launch samples")
    print(df.head())
