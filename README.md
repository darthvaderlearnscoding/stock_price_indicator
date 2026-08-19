# 📈 Stock Price Indicator Model — Linear Regression

**Class 11 — Artificial Intelligence Project**

A machine learning model that predicts S&P 500 index prices using Linear Regression, built with Python.

---

## 🎯 Aim

To build a stock price indicator model that learns from historical S&P 500 closing prices and predicts future prices using the Linear Regression algorithm.

---

## 📁 Files in this Repository

| File | Description |
|------|-------------|
| `stock_price_model.py` | Main Python code for the model |
| `README.md` | Project overview (this file) |

---

## 🧠 How It Works

The model follows these steps:

1. **Download data** — Fetches 50 year of S&P 500 daily closing prices using `yfinance`
2. **Prepare data** — Converts dates to day numbers (Day 1, 2, 3...)
3. **Train** — Fits a Linear Regression line using 80% of the data
4. **Test** — Evaluates accuracy on the remaining 20%
5. **Predict** — Forecasts prices for the next 30 days
6. **Visualise** — Plots actual vs predicted prices

### Formula Used

```
Y = mX + c
```
- **Y** = Predicted price
- **X** = Day number
- **m** = Slope (rate of price change per day)
- **c** = Intercept (base price)

---

## 📦 Libraries Required

Install all dependencies with:

```bash
pip install numpy pandas matplotlib scikit-learn yfinance
```

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical calculations |
| `pandas` | Data handling |
| `matplotlib` | Plotting graphs |
| `scikit-learn` | Linear Regression model |
| `yfinance` | Download stock data from Yahoo Finance |

---

## ▶️ How to Run

```bash
python code.py
```
And if bash is not available then just open the jpyter notebook file the one with (ipynb) extension
and just run the cell in which the code is written

The script will:
- Print the model formula (Y = mX + c)
- Show R² score and Mean Absolute Error
- Display a table of actual vs predicted prices
- Save a graph as `stock_prediction_plot.png`

---

## 📊 Sample Output

```
Model Formula: Y = 3.1452 * X + 3820.44
R² Score            : 0.8721
Mean Absolute Error : $94.23
Predicted price (30 days from now): $4891.60
```

---

## ⚠️ Limitations

- Assumes a straight-line trend — real markets are non-linear
- Does not account for news, earnings, or global events.
- For educational purposes only — not for real trading.
-markets move on volatility and volume buyed not just the previous price.

---

## 📚 References

- Scikit-learn documentation: https://scikit-learn.org
- Yahoo Finance data via yfinance: https://pypi.org/project/yfinance
- S&P 500 Index: https://www.spglobal.com

## contributions 
-Ananya Rawal llth (pcm)
-Devam Jiraffe 11th (pcm)
-Tanya Goswami 11th (pcm)
-Binish Patel  11th (pcm)
                                              THANK YOU   
