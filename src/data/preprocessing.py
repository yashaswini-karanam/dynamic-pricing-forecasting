
import pandas as pd
from pathlib import Path


def load_processed_data(file_path):
    """
    Load the engineered retail sales dataset.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = [
        "date",
        "store",
        "item",
        "sales",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        "rolling_mean_7",
        "rolling_mean_14",
        "rolling_mean_28",
        "rolling_std_7"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values(
        ["store", "item", "date"]
    ).reset_index(drop=True)

    # Remove rows that lack sufficient historical data
    initial_rows = len(df)

    df = df.dropna(subset=required_columns)

    removed_rows = initial_rows - len(df)

    print(f"Rows removed due to missing values: {removed_rows}")
    print(f"Rows remaining: {len(df)}")

# Final validation
    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values still exist after cleaning."
        )

    if df.duplicated(
        subset=["date", "store", "item"]
    ).any():
        raise ValueError(
            "Duplicate date-store-item records found."
        )

    return df
