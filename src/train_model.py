# code for train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import xgboost as xgb
import lightgbm as lgb
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Add the 'src' directory to the path to import data_generation and data_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))
from data_generation import generate_rocket_data
from data_utils import load_rocket_data

# --- CONFIGURATION DICTIONARY ---
# All adjustable parameters for the model training pipeline are stored here.
CONFIG = {
    # File paths
    "DATA_PATH": 'data/generated_launches.csv',
    "REAL_DATA_PATH": 'data/real_launches.csv',
    "MODEL_PATH": 'models/trained_model.pkl',
    "PLOT_PATH": 'models/model_performance.png',

    # Data splitting parameters
    "TEST_SIZE": 0.2,
    "RANDOM_SEED": 42,
    
    # Preprocessing and feature definitions
    "FEATURES": {
        "numeric": ['propellant_mass_kg', 'structural_mass_kg', 'isp_seconds', 'delta_v'],
        "categorical": ['target_orbit'],
        "target": 'payload_mass_kg'
    },

    # Model parameters
    "MODELS": {
        "Random Forest": {
            "regressor": RandomForestRegressor,
            "params": {"n_estimators": 100, "random_state": 42}
        },
        "XGBoost": {
            "regressor": xgb.XGBRegressor,
            "params": {"n_estimators": 100, "random_state": 42}
        },
        "LightGBM": {
            "regressor": lgb.LGBMRegressor,
            "params": {"n_estimators": 100, "random_state": 42}
        }
    }
}

def ensure_directory_exists(file_path):
    """
    Ensures the directory for a given file path exists.
    If the directory does not exist, it is created.
    
    Args:
        file_path (str): The full path to the file.
    """
    output_dir = os.path.dirname(file_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        print(f"Ensured directory exists: {output_dir}")

def load_and_preprocess_data():
    """Load and preprocess the rocket data using paths from the config."""
    # Load the data
    try:
        full_df = load_rocket_data(CONFIG["REAL_DATA_PATH"], CONFIG["DATA_PATH"])
    except ValueError as e:
        print(f"Error: {e}")
        return None, None, None, None

    # --- FIX: Drop rows with missing target values ---
    # The model cannot train if the target variable (payload_mass_kg) is missing.
    target_feature = CONFIG["FEATURES"]["target"]
    full_df.dropna(subset=[target_feature], inplace=True)
    
    # Separate features and target from the config
    X = full_df.drop([target_feature, 'data_source'], axis=1, errors='ignore')
    y = full_df[target_feature]
    
    # Define preprocessing for different column types
    numeric_features = CONFIG["FEATURES"]["numeric"]
    categorical_features = CONFIG["FEATURES"]["categorical"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', 'passthrough', numeric_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    return X, y, preprocessor, full_df

def train_and_evaluate_models(X, y, preprocessor):
    """Train and evaluate multiple regression models using parameters from the config."""
    if X is None or y is None or preprocessor is None:
        return None, None, None
        
    # Split the data using parameters from the config
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=CONFIG["TEST_SIZE"], random_state=CONFIG["RANDOM_SEED"]
    )
    
    results = {}
    
    # Iterate through models defined in the config
    for name, model_info in CONFIG["MODELS"].items():
        # Create pipeline with the regressor and its parameters
        model = model_info["regressor"](**model_info["params"])
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('regressor', model)
        ])
        
        # Train the model
        pipeline.fit(X_train, y_train)
        
        # Make predictions
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[name] = {
            'model': pipeline,
            'mse': mse,
            'mae': mae,
            'r2': r2,
            'predictions': y_pred
        }
        
        print(f"{name}:")
        print(f"  MSE: {mse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R²: {r2:.4f}")
        print()
    
    return results, X_test, y_test

def plot_results(results, X_test, y_test):
    """Create visualization of model performance and save it to the config path."""
    if not results or X_test is None or y_test is None:
        print("No results to plot. Exiting.")
        return
        
    # Ensure the output directory for the plot exists
    ensure_directory_exists(CONFIG["PLOT_PATH"])

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Plot 1: Actual vs Predicted for the best model
    best_model_name = max(results.items(), key=lambda x: x[1]['r2'])[0]
    best_predictions = results[best_model_name]['predictions']
    
    axes[0, 0].scatter(y_test, best_predictions, alpha=0.5)
    axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    axes[0, 0].set_xlabel('Actual Payload Mass (kg)')
    axes[0, 0].set_ylabel('Predicted Payload Mass (kg)')
    axes[0, 0].set_title(f'Actual vs Predicted - {best_model_name}')
    
    # Plot 2: Residuals for the best model
    residuals = y_test - best_predictions
    axes[0, 1].scatter(best_predictions, residuals, alpha=0.5)
    axes[0, 1].axhline(y=0, color='r', linestyle='--')
    axes[0, 1].set_xlabel('Predicted Payload Mass (kg)')
    axes[0, 1].set_ylabel('Residuals')
    axes[0, 1].set_title(f'Residual Plot - {best_model_name}')
    
    # Plot 3: Feature importance
    best_pipeline = results[best_model_name]['model']
    # Check if the regressor has a feature_importances_ attribute (e.g., Random Forest, XGBoost)
    if hasattr(best_pipeline.named_steps['regressor'], 'feature_importances_'):
        # Get feature names after preprocessing
        numeric_features = CONFIG["FEATURES"]["numeric"]
        categorical_features = CONFIG["FEATURES"]["categorical"]
        feature_names = numeric_features.copy()
        try:
            ohe = best_pipeline.named_steps['preprocessor'].named_transformers_['cat']
            feature_names.extend(ohe.get_feature_names_out(categorical_features))
        except KeyError:
            # Handle cases where OneHotEncoder is not in the pipeline
            pass
        
        importances = best_pipeline.named_steps['regressor'].feature_importances_
        indices = np.argsort(importances)[::-1]
        
        axes[1, 0].barh(range(len(indices)), importances[indices], align='center')
        axes[1, 0].set_yticks(range(len(indices)))
        axes[1, 0].set_yticklabels([feature_names[i] for i in indices])
        axes[1, 0].set_xlabel('Feature Importance')
        axes[1, 0].set_title('Feature Importance')
    else:
        # If the model doesn't have feature importances, plot an empty subplot
        axes[1, 0].set_title('Feature Importance (Not available for this model)')
        axes[1, 0].set_xticks([])
        axes[1, 0].set_yticks([])

    # Plot 4: Model comparison
    model_names = list(results.keys())
    r2_scores = [results[name]['r2'] for name in model_names]
    
    axes[1, 1].barh(model_names, r2_scores)
    axes[1, 1].set_xlabel('R² Score')
    axes[1, 1].set_title('Model Comparison (R² Score)')
    for i, v in enumerate(r2_scores):
        axes[1, 1].text(v + 0.01, i, f'{v:.4f}', va='center')
    
    plt.tight_layout()
    plt.savefig(CONFIG["PLOT_PATH"])
    plt.show()

def save_best_model(results):
    """Select the best model and save it to the path defined in the config."""
    # Find the best model based on R² score
    best_model_name = max(results.items(), key=lambda x: x[1]['r2'])[0]
    best_model = results[best_model_name]['model']
    
    # Ensure the output directory for the model exists
    ensure_directory_exists(CONFIG["MODEL_PATH"])
    
    # Save the model using joblib
    joblib.dump(best_model, CONFIG["MODEL_PATH"])
    print(f"Saved best model ({best_model_name}) to {CONFIG['MODEL_PATH']}")

if __name__ == "__main__":
    # Load and preprocess data
    X, y, preprocessor, full_df = load_and_preprocess_data()
    
    if X is not None and not X.empty:
        # Optional: Analyze data sources
        if 'data_source' in full_df.columns:
            source_counts = full_df['data_source'].value_counts()
            print("Data sources:")
            for source, count in source_counts.items():
                print(f"  {source}: {count} records")

        # Train and evaluate models
        results, X_test, y_test = train_and_evaluate_models(X, y, preprocessor)
        
        if results:
            # Save the best model
            save_best_model(results)
            
            # Create visualizations
            plot_results(results, X_test, y_test)
