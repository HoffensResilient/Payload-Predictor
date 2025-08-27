# code for predict.py
import pandas as pd
import joblib
import os
import sys
import numpy as np

# Add the 'src' directory to the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_utils import calculate_missing_values

# --- Import the HTML report generator from the new file ---
from generate_report import generate_html_report

# --- CONFIGURATION DICTIONARY ---
# All adjustable parameters for the script are stored here.
CONFIG = {
    "MODEL_PATH": 'models/trained_model.pkl',
    "DATA_PATH": 'data/real_launches.csv',
    "REPORT_PATH": 'reports/prediction_analysis.html',
    "ANALYSIS_CSV_PATH": 'data/predictions_analysis.csv'
}


def predict_payload_for_dataset(model_path, data_path):
    """Predict payload mass for all rockets in the dataset"""
    # Load the trained model
    try:
        model = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}. Please run train_model.py first.")
        sys.exit(1)

    # Load the rocket data
    try:
        rocket_data = pd.read_csv(data_path)
    except FileNotFoundError:
        print(f"Error: Data file not found at {data_path}.")
        sys.exit(1)
    
    # Make a copy for prediction
    prediction_data = rocket_data.copy()
    
    # Calculate any missing values using physics
    prediction_data = calculate_missing_values(prediction_data)
    
    # Check if we have the required features for prediction
    required_features = ['propellant_mass_kg', 'structural_mass_kg', 'isp_seconds', 'delta_v', 'target_orbit']
    
    # Note: Using try/except with a simple check is often better than a long list of checks
    try:
        X_pred = prediction_data[required_features]
    except KeyError as e:
        print(f"Warning: Missing required feature for prediction: {e}")
        return None
    
    # Make predictions
    predictions = model.predict(X_pred)
    
    # Add predictions to the dataframe
    prediction_data['predicted_payload_kg'] = predictions
    
    # Compare with actual values if available
    if 'payload_mass_kg' in prediction_data.columns:
        prediction_data['prediction_error_kg'] = prediction_data['predicted_payload_kg'] - prediction_data['payload_mass_kg']
        prediction_data['prediction_error_pct'] = (prediction_data['prediction_error_kg'] / prediction_data['payload_mass_kg']) * 100
    
    return prediction_data


def analyze_predictions(prediction_results):
    """Analyze and display the prediction results"""
    print("=" * 80)
    print("ROCKET PAYLOAD PREDICTION ANALYSIS")
    print("=" * 80)
    
    # Display predictions for all rockets
    display_columns = ['rocket_name', 'target_orbit', 'payload_mass_kg', 'predicted_payload_kg']
    if 'prediction_error_kg' in prediction_results.columns:
        display_columns.extend(['prediction_error_kg', 'prediction_error_pct'])
    
    print("\nPrediction Results:")
    print(prediction_results[display_columns].to_string(index=False))
    
    # Analyze rockets with missing actual payload data
    missing_actual = prediction_results[prediction_results['payload_mass_kg'].isna()]
    if not missing_actual.empty:
        print("\n" + "=" * 80)
        print("PREDICTIONS FOR ROCKETS WITH MISSING PAYLOAD DATA")
        print("=" * 80)
        for _, row in missing_actual.iterrows():
            print(f"{row['rocket_name']} to {row['target_orbit']}: {row['predicted_payload_kg']:.2f} kg")
    
    # Analyze prediction accuracy for rockets with known payload
    known_payload = prediction_results[prediction_results['payload_mass_kg'].notna()]
    if not known_payload.empty:
        print("\n" + "=" * 80)
        print("PREDICTION ACCURACY ANALYSIS")
        print("=" * 80)
        
        avg_error_kg = known_payload['prediction_error_kg'].abs().mean()
        avg_error_pct = known_payload['prediction_error_pct'].abs().mean()
        
        print(f"Average absolute error: {avg_error_kg:.2f} kg ({avg_error_pct:.2f}%)")
        
        # Show most accurate predictions
        known_payload_sorted = known_payload.sort_values('prediction_error_pct')
        print("\nMost accurate predictions:")
        for _, row in known_payload_sorted.head(3).iterrows():
            print(f"{row['rocket_name']}: Error {row['prediction_error_kg']:.2f} kg ({row['prediction_error_pct']:.2f}%)")
        
        # Show least accurate predictions
        print("\nLeast accurate predictions:")
        for _, row in known_payload_sorted.tail(3).iterrows():
            print(f"{row['rocket_name']}: Error {row['prediction_error_kg']:.2f} kg ({row['prediction_error_pct']:.2f}%)")


if __name__ == "__main__":
    # Ensure necessary directories exist
    os.makedirs(os.path.dirname(CONFIG["REPORT_PATH"]), exist_ok=True)
    os.makedirs(os.path.dirname(CONFIG["ANALYSIS_CSV_PATH"]), exist_ok=True)
    
    # Predict payload for all rockets in the dataset
    prediction_results = predict_payload_for_dataset(
        CONFIG["MODEL_PATH"], 
        CONFIG["DATA_PATH"]
    )
    
    if prediction_results is not None:
        # Analyze and display the results
        analyze_predictions(prediction_results)
        
        # Save results to file
        prediction_results.to_csv(CONFIG["ANALYSIS_CSV_PATH"], index=False)
        print(f"\nDetailed results saved to: {CONFIG['ANALYSIS_CSV_PATH']}")
        
        # Generate the HTML report
        print(f"\nGenerating HTML report at {CONFIG['REPORT_PATH']}...")
        report_df = prediction_results.copy()
        report_df = report_df.rename(columns={'payload_mass_kg': 'Actual Payload (kg)', 'predicted_payload_kg': 'Predicted Payload (kg)'})
        generate_html_report(report_df[['rocket_name', 'Actual Payload (kg)', 'Predicted Payload (kg)', 'prediction_error_pct']], 
                             CONFIG["REPORT_PATH"], 
                             "Rocket Payload Prediction Analysis")
        print("HTML report generated successfully.")
        
        # Show specific prediction for Mach24Orbitals
        mach24 = prediction_results[prediction_results['rocket_name'] == 'Mach24Orbitals']
        if not mach24.empty:
            print("\n" + "=" * 80)
            print("MACH24ORBITALS SPECIFIC PREDICTION")
            print("=" * 80)
            row = mach24.iloc[0]
            print(f"Rocket: {row['rocket_name']}")
            print(f"Target: {row['target_orbit']}")
            print(f"Predicted payload: {row['predicted_payload_kg']:.2f} kg")
            
            # Compare with actual if available
            if not pd.isna(row['payload_mass_kg']):
                print(f"Actual payload: {row['payload_mass_kg']} kg")
                print(f"Prediction error: {row['prediction_error_kg']:.2f} kg ({row['prediction_error_pct']:.2f}%)")
