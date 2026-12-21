import pandas as pd
import pytest
from src.models.predict import predict_demand


def test_prediction_returns_value():
    sample = pd.DataFrame([{
        'year': 2017, 'month': 12, 'day': 31,
        'day_of_week': 6, 'day_of_year': 365,
        'quarter': 4, 'is_weekend': 1,
        'store': 1, 'item': 1,
        'lag_1': 20, 'lag_7': 18,
        'lag_14': 22, 'lag_28': 19,
        'rolling_mean_7': 20,
        'rolling_mean_14': 19,
        'rolling_mean_28': 18,
        'rolling_std_7': 3
    }])

    result = predict_demand(sample)

    assert len(result) == 1
    assert result[0] >= 0


def test_missing_features_raises_error():
    sample = pd.DataFrame([{'year': 2017}])

    with pytest.raises(ValueError):
        predict_demand(sample)