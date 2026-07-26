# ============================================================
#  Stock Price Indicator Model — Linear Regression
#  Class 11 AI Project
#  Dataset: S&P 500 Index (^GSPC) via yfinance
# ============================================================

# --- Step 1: Import Libraries ---
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error


# ============================================================
# Step 2: Download S&P 500 Data
# ============================================================

print("Downloading S&P 500 data...")
data = yf.download("^GSPC", start="2023-01-01", end="2024-01-01")

# Keep only the closing price
data = data[["Close"]].copy()
data.dropna(inplace=True)

print(f"Total trading days loaded: {len(data)}")
print("\nFirst 5 rows of data:")
print(data.head())


# ============================================================
# Step 3: Prepare the Data
# ============================================================

# Convert dates to day numbers (Day 1, 2, 3 ...)
data["Day"] = np.arange(1, len(data) + 1)

X = data[["Day"]].values   # Input  → day numbers (2D array for sklearn)
Y = data["Close"].values   # Output → closing prices


# ============================================================
# Step 4: Split into Training and Testing Sets
# ============================================================
# 80% of data trains the model, 20% is used to test it

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, shuffle=False
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")


# ============================================================
# Step 5: Train the Linear Regression Model
# ============================================================

model = LinearRegression()
model.fit(X_train, Y_train)

m = model.coef_[0]        # Slope
c = model.intercept_      # Intercept

print(f"\n--- Model Formula ---")
print(f"Y = {m:.4f} * X + {c:.4f}")
print(f"Slope (m)     : {m:.4f}  (price change per day)")
print(f"Intercept (c) : {c:.4f}  (base price at day 0)")


# ============================================================
# Step 6: Make Predictions
# ============================================================

Y_pred_test = model.predict(X_test)

# Predict next 30 days beyond the dataset
last_day = data["Day"].max()
future_days = np.arange(last_day + 1, last_day + 31).reshape(-1, 1)
future_prices = model.predict(future_days)

print(f"\nPredicted S&P 500 price 30 days from now: ${future_prices[-1]:.2f}")


# ============================================================
# Step 7: Evaluate the Model
# ============================================================

r2  = r2_score(Y_test, Y_pred_test)
mae = mean_absolute_error(Y_test, Y_pred_test)

print(f"\n--- Model Evaluation ---")
print(f"R² Score             : {r2:.4f}  (1.0 = perfect fit)")
print(f"Mean Absolute Error  : ${mae:.2f}  (average prediction error in dollars)")


# ============================================================
# Step 8: Plot the Results
# ============================================================

plt.figure(figsize=(12, 6))

# Actual prices
plt.plot(data["Day"], data["Close"],
         color="steelblue", label="Actual S&P 500 Price", linewidth=1.5)

# Regression line over training + testing period
all_days = data[["Day"]].values
plt.plot(all_days, model.predict(all_days),
         color="darkorange", linestyle="--", label="Regression Line", linewidth=2)

# Future predictions
plt.plot(future_days, future_prices,
         color="green", linestyle="--", label="Future Prediction (30 days)", linewidth=2)

# Vertical line separating train / test
split_day = X_test[0][0]
plt.axvline(x=split_day, color="red", linestyle=":", linewidth=1.2, label="Train / Test Split")

plt.title("S&P 500 Stock Price Prediction — Linear Regression", fontsize=14, fontweight="bold")
plt.xlabel("Day Number")
plt.ylabel("Closing Price (USD)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("stock_prediction_plot.png", dpi=150)
plt.show()
print("\nPlot saved as stock_prediction_plot.png")


# ============================================================
# Step 9: Show a Sample Prediction Table
# ============================================================

print("\n--- Sample: Actual vs Predicted (last 10 test days) ---")
results = pd.DataFrame({
    "Day"       : X_test[-10:].flatten(),
    "Actual ($)": Y_test[-10:].round(2),
    "Predicted ($)" : Y_pred_test[-10:].round(2),
    "Error ($)" : (Y_test[-10:] - Y_pred_test[-10:]).round(2)
})
print(results.to_string(index=False))
