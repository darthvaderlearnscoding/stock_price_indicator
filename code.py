import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

def download_sp500_data(period: str = "50y") -> pd.DataFrame:
    # yfinance often returns MultiIndex columns; flattening them avoids issues
    data = yf.download("^GSPC", period=period, interval="1d", progress=False)
    if data.empty:
        raise RuntimeError("No data returned from yfinance for ^GSPC.")
    
    # Force single-level column index if it is a MultiIndex
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
        
    data = data[["Close"]].dropna().reset_index()
    
    # Feature Engineering: Use yesterday's price (Lag_1) to predict today's price
    data["Lag_1"] = data["Close"].shift(1)
    data = data.dropna().reset_index(drop=True)
    return data

def train_test_split_chrono(data: pd.DataFrame, train_ratio: float = 0.8):
    split_index = int(len(data) * train_ratio)
    train = data.iloc[:split_index].copy()
    test = data.iloc[split_index:].copy()
    return train, test

def fit_models(X_train, y_train):
    models = {
        "LinearRegression": LinearRegression(),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=100, random_state=42),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models

def evaluate_model(model, X, y):
    predictions = model.predict(X)
    return {
        "r2": r2_score(y, predictions),
        "mae": mean_absolute_error(y, predictions),
        "predictions": predictions,
    }

def main():
    # 1. Load and prepare data
    data = download_sp500_data(period="1y")
    train, test = train_test_split_chrono(data, train_ratio=0.8)
    
    # 2. Define Features (X) and Target (y)
    # Using 'Lag_1' as the feature instead of a sequential 'Day' number
    X_train = train[["Lag_1"]].values
    y_train = train["Close"].values.ravel()  # .ravel() fixes the DataConversionWarning
    
    X_test = test[["Lag_1"]].values
    y_test = test["Close"].values.ravel()    # .ravel() fixes the DataConversionWarning
    
    # 3. Train and Evaluate
    models = fit_models(X_train, y_train)
    evaluations = {
        name: evaluate_model(model, X_test, y_test)
        for name, model in models.items()
    }
    
    print("Model performance on the last 20% of the data:")
    for name, metrics in evaluations.items():
        print(f"{name}")
        print(f"  R^2 score: {metrics['r2']:.4f}")
        print(f"  Mean Absolute Error: {metrics['mae']:.4f}")
        
    # 4. Plot Results
    plt.figure(figsize=(12, 6))
    plt.plot(data["Date"], data["Close"], label="Actual Close", color="#1f77b4", linewidth=2)
    plt.plot(test["Date"], evaluations["LinearRegression"]["predictions"], label="LinearRegression Predictions", linestyle="--", color="#ff7f0e")
    plt.plot(test["Date"], evaluations["RandomForestRegressor"]["predictions"], label="RandomForestRegressor Predictions", linestyle="--", color="#2ca02c")
    plt.xlabel("Date")
    plt.ylabel("S&P 500 Close Price")
    plt.title("S&P 500 Daily Close Price: Actual vs Lag-1 Predictions")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("stock_prediction_plot.png")
    print("Plot saved to stock_prediction_plot.png")

if __name__ == "__main__":
    main()
