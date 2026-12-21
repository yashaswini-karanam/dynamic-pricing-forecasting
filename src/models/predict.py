import joblib
import pandas as pd
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "random_forest_model.pkl"

model = joblib.load(MODEL_PATH)


def predict_demand(input_data):
    """
    Predict demand using the saved Random Forest pipeline.
    input_data must contain the 17 training features.
    """
    if not isinstance(input_data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if len(input_data) == 0:
        raise ValueError("Input data cannot be empty.")

    required_features = [
    'year', 'month', 'day', 'day_of_week', 'day_of_year',
    'quarter', 'is_weekend', 'store', 'item',
    'lag_1', 'lag_7', 'lag_14', 'lag_28',
    'rolling_mean_7', 'rolling_mean_14',
    'rolling_mean_28', 'rolling_std_7'
    ]

    missing_features = set(required_features) - set(input_data.columns)

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    predictions = model.predict(input_data)

    return predictions