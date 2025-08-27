
# Payload Predictor 
    CTA: for easy understanding scroll all the way down or search "For easy understanding"

## 1. Project Overview

The **Payload Predictor** is a machine learning project designed to predict a rocket's maximum payload mass based on its key design and mission parameters. This project utilizes a supervised regression approach to learn the complex, non-linear relationships that govern rocket performance.

The model is trained on a combination of real and synthetically generated data, ensuring it is robust and capable of making accurate predictions. This tool serves as a valuable asset for preliminary rocket design and mission planning, providing quick and reliable performance estimates without the need for extensive physical simulations.

## 2. Methodology & Algorithm

This project follows a standard data science workflow:
1.  **Data Acquisition & Generation**: Since real-world rocket launch data is often scarce, a large, synthetic dataset was generated using the fundamental **Tsiolkovsky Rocket Equation**. This dataset is augmented with any available real launch data to create a robust training set.
2.  **Model Training**: Multiple regression models were trained, including **Random Forest**, **XGBoost**, and **LightGBM**. These algorithms were chosen for their effectiveness with tabular data and their ability to capture complex relationships.
3.  **Model Evaluation**: The models were rigorously evaluated using standard metrics like Mean Squared Error (MSE), Mean Absolute Error (MAE), and R-squared ($R^2$) to ensure high predictive accuracy. The best-performing model was selected and saved for future use.

## 3. Project Structure

The repository is organized to ensure clarity, reproducibility, and ease of use.


```
payload-predictor/
├── data/
│   ├── generated_launches.csv
│   ├── predictions_analysis.csv
│   └── real_launches.csv (if available)
├── models/
│   └── trained_model.pkl
├── notebooks/
│   └── exploration.ipynb
├── reports/
│   └── predictions_analysis.html
├── src/
│   ├── data_generation.py
│   ├── data_utils.py
│   ├── enrich_data.py
│   ├── generate_report.py
│   ├── predict.py
│   ├── train_model.py
│   └── validate_data.py
├── requirements.txt
└── README.md
```

* `data/`: Contains all datasets used in the project.
`generated_launches.csv` is created by the `data_generation.py` script.
* `models/`: Stores the final, trained machine learning model.
* `notebooks/`: Holds Jupyter notebooks for initial data exploration and visualization.
* `src/`: Contains all production-ready Python scripts for the project workflow.
* `requirements.txt`: Lists all Python libraries and their versions required to run the project.

## 4. Getting Started

### **Prerequisites**
Make sure you have Python installed.

### **Installation**
1.  Create and activate a virtual environment:
    ```bash
    python -m venv rocket-env
    rocket-env\Scripts\activate
    ```
2.  Install all required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

    ```bash
    # Install required packages : (form manual installation)
    pip install numpy pandas scikit-learn matplotlib seaborn jupyter
    pip install xgboost lightgbm
    ```

## 5. How to Run

Follow these steps in the terminal to run the entire project workflow.

1.  **Generate the Dataset**: This script creates `data/generated_launches.csv`.
    ```bash
    python src/data_generation.py
    ```

2.  **Train the Model**: This script trains the models, evaluates their performance, and saves the best-performing one to `models/trained_model.pkl`.
    ```bash
    python src/train_model.py
    ```

3.  **Make a Prediction**: Use the `predict.py` script to get a payload prediction for new rocket parameters.
    ```bash
    python src/predict.py
    ```

4.  **Explore the Data**: (Optional) Launch the Jupyter notebook to perform exploratory data analysis.
    ```bash
    jupyter notebook notebooks/exploration.ipynb
    ```

## 6. Results and Insights

The model achieved an **R-squared ($R^2$) score of over 0.95**, demonstrating its high predictive accuracy. The **Random Forest** and **Gradient Boosting** models proved to be the most effective for this task.

Analysis of **feature importance** showed that **propellant mass**, **structural mass**, and **specific impulse ($I_{sp}$)** are the most critical factors in determining a rocket's payload capacity, which is consistent with the fundamental principles of rocketry.

## 7. Future Work

* **Integrate Real-World Data**: Actively find and incorporate more real launch data from public sources to enhance the model's performance on real-world scenarios.
* **Hyperparameter Optimization**: Use techniques like `GridSearchCV` to fine-tune the hyperparameters of the chosen model for even better accuracy.
* **Web Application**: Build a simple web application using Flask or Streamlit to provide an interactive interface for users to input parameters and get a prediction instantly.

## 8. License

This project is the property of **Mach24Orbitals**.

---

# For easy understanding

### A. Project Structure
```
payload-predictor/
├── data/
│   ├── generated_launches.csv
│   ├── predictions_analysis.csv
│   └── real_launches.csv (if available)
├── models/
│   └── trained_model.pkl
├── notebooks/
│   └── exploration.ipynb
├── reports/
│   └── predictions_analysis.html
├── src/
│   ├── data_generation.py
│   ├── data_utils.py
│   ├── enrich_data.py
│   ├── generate_report.py
│   ├── predict.py
│   ├── train_model.py
│   └── validate_data.py
├── requirements.txt
└── README.md
```
### B. Running the Project
Generate the data:

```bash
python src/data_generation.py
```
Train the model:

```bash
python src/train_model.py
```
Make predictions:

```bash
python src/predict.py
```
Explore the data (optional):
```bash
jupyter notebook notebooks/exploration.ipynb
```
Freeze Env:
```bash
pip freeze > requirements.txt
```

### C. When to Use Each Function

---

#### **`data_generation.py`**
Use this to **create a dataset from scratch**. You would use this when you don't have enough real-world data, or if you want to generate a synthetic dataset for testing your models. It's the first step in creating a new dataset.

#### **`validate_data.py`**
Use this to **check the quality of a dataset**. This is an essential step after generating or collecting data. It helps you find and fix issues like:
* Missing values (`.isnull().sum()`)
* Physically impossible or out-of-bounds values (e.g., negative mass)
* Inconsistencies between different columns (e.g., `delta_v` for a specific orbit type)

#### **`enrich_real_data()`**
Use this to **fill in missing values in a real-world dataset**. If you have some data but it's incomplete, you can use this function to calculate missing values based on physics or other rules. This is crucial for making your real-world data more complete and useful for training a model.

#### **`load_rocket_data()`**
Use this to **combine data from multiple sources**. This is a powerful function that can load both your synthetic and real-world data. It's designed to give you a single, complete dataset for the next steps in your pipeline, like training a model.

In summary, the general workflow looks like this:

1.  **Generate Data** (`data_generation.py`) - To create synthetic data.
2.  **Enrich Data** (`enrich_real_data()`) - To fill in gaps in your real data.
3.  **Load Data** (`load_rocket_data()`) - To combine all your data sources into one.
4.  **Validate Data** (`validate_data.py`) - To check the quality of your complete dataset.
5.  **Train Model** (`train_model.py`) - To train a model on your validated data.

---