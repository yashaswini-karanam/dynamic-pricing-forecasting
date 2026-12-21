
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "models" / "random_forest_model_compressed.pkl"
DATA_PATH = BASE_DIR / "data" / "forecast_history.csv"
st.set_page_config(
    page_title="Retail Demand Forecasting",
    page_icon="📊",
    layout="wide"
)

st.title("Retail Demand Forecasting")
st.caption("One-day-ahead sales prediction using Machine Learning")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return df.sort_values(["store", "item", "date"])

model = load_model()
df = load_data()

st.sidebar.header("Forecast Settings")

store = st.sidebar.selectbox(
    "Select Store",
    sorted(df["store"].unique())
)

item = st.sidebar.selectbox(
    "Select Item",
    sorted(df["item"].unique())
)

history = df[
    (df["store"] == store) &
    (df["item"] == item)
].sort_values("date")

if len(history) < 28:
    st.error("Not enough historical data.")
    st.stop()

last_date = history["date"].max()
forecast_date = last_date + pd.Timedelta(days=1)
sales = history["sales"].tail(28).tolist()

st.subheader("Selected Store Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Store", store)
col2.metric("Item", item)
col3.metric("Last Recorded Sales", int(sales[-1]))

# Construct next-day features
features = pd.DataFrame([{
    "year": forecast_date.year,
    "month": forecast_date.month,
    "day": forecast_date.day,
    "day_of_week": forecast_date.dayofweek,
    "day_of_year": forecast_date.dayofyear,
    "quarter": forecast_date.quarter,
    "is_weekend": int(forecast_date.dayofweek >= 5),
    "store": store,
    "item": item,
    "lag_1": sales[-1],
    "lag_7": sales[-7],
    "lag_14": sales[-14],
    "lag_28": sales[-28],
    "rolling_mean_7": pd.Series(sales[-7:]).mean(),
    "rolling_mean_14": pd.Series(sales[-14:]).mean(),
    "rolling_mean_28": pd.Series(sales).mean(),
    "rolling_std_7": pd.Series(sales[-7:]).std()
}])

if st.sidebar.button("Generate Forecast"):
    prediction = model.predict(features)[0]

    st.divider()
    st.subheader("Next-Day Demand Forecast")

    st.metric(
        label=f"Predicted Sales for {forecast_date.date()}",
        value=f"{max(0, prediction):.0f} units"
    )

    st.line_chart(
        history.tail(30).set_index("date")["sales"]
    )

    st.success("Forecast generated successfully.")

else:
    st.info("Select a store and item, then click Generate Forecast.")
