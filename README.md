# Retail Demand Forecasting

An end-to-end machine learning project that predicts daily retail product demand using historical sales data. The project combines time-series feature engineering, machine learning, model evaluation, and an interactive Streamlit dashboard to support inventory planning and demand-based decisions.

## Project Overview

Accurately estimating product demand helps retailers make better inventory decisions, reduce overstocking, and minimize stockouts.

This project uses historical sales data across multiple stores and items to forecast demand using a Random Forest Regressor.

Users can select a store and item in the Streamlit dashboard to generate a next-day demand prediction based on historical sales patterns.

## Key Features

- Exploratory Data Analysis (EDA) to understand sales trends and patterns.
- Time-series feature engineering using lag and rolling statistics.
- Chronological train-test split to evaluate future-period predictions.
- Machine learning model training and evaluation.
- Comparison against a naive lag-based baseline.
- Interactive Streamlit dashboard for demand prediction.
- Reusable prediction and preprocessing modules.

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Model Serialization | Joblib |
| Dashboard | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Dataset

The project uses the **Store Item Demand Forecasting** dataset from Kaggle.

Dataset characteristics:
- 913,000 daily sales records.
- 10 stores.
- 50 unique items.
- Historical data covering 2013–2017.
- Target variable: `sales`.

The dataset contains historical sales information, not actual product prices or promotional data. Therefore, this project focuses on demand forecasting rather than directly predicting optimal selling prices.

## Machine Learning Workflow

### 1. Exploratory Data Analysis
- Analyzed sales distributions and trends.
- Examined store-wise and item-wise sales patterns.
- Investigated weekly and seasonal sales behavior.

### 2. Feature Engineering

Created time-based features:
- Year, month, day, quarter.
- Day of week and day of year.
- Weekend indicator.

Created historical sales features:
- Lag features: 1, 7, 14, and 28 days.
- Rolling means: 7, 14, and 28 days.
- Rolling standard deviation: 7 days.

Rolling features use shifted historical sales to avoid target leakage.

### 3. Model Training

Evaluated three regression algorithms:
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

A chronological split was used, with the final 90 days reserved for testing.

The Random Forest model achieved the best performance among the evaluated models.

### 4. Model Evaluation

Final held-out test results:

| Metric | Random Forest |
|---|---:|
| MAE | 6.23 |
| RMSE | 8.18 |
| MAPE | 13.56% |
| WAPE | 11.40% |

The Random Forest model also improved MAE by approximately 41.5% compared with the naive lag-1 baseline.

Note: MAPE can be less reliable when actual sales values are zero or close to zero. WAPE is included as an aggregate error metric.

## Project Structure

```text
retail-demand-forecasting/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── forecast_history.csv
│
├── models/
│   └── random_forest_model_compressed.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│   ├── data/
│   │   └── preprocessing.py
│   └── models/
│       └── predict.py
│
├── tests/
│   └── test_prediction.py
│
├── .gitignore
└── requirements.txt
```

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/yashaswini-karanam/dynamic-pricing-forecasting.git
```

### 2. Navigate to the project directory

```bash
cd dynamic-pricing-forecasting
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the Streamlit application

```bash
python -m streamlit run app/streamlit_app.py
```

The dashboard will open in your browser.

## Important Note About Predictions

The dataset ends on December 31, 2017. The current dashboard demonstrates a next-day forecast using the available historical data, rather than a live forecast for the present date.

The model is trained on historical sales data and does not account for real-time prices, discounts, promotions, weather, or external market conditions.

## Future Improvements

- Integrate real-time sales data.
- Incorporate product prices and promotional information.
- Explore inventory optimization and stockout-risk indicators.
- Deploy the application to a cloud platform.
- Expand automated testing and monitoring.

## Author

**Yashaswini Karanam**

GitHub: [yashaswini-karanam](https://github.com/yashaswini-karanam)
