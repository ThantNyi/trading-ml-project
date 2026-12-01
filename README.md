# Stock Price Direction Prediction with XGBoost

A machine learning project that predicts whether Apple (AAPL) stock will close **higher or lower the next day**, then tests the predictions as a simple trading strategy against buy-and-hold.

## Overview

- **Goal:** classify next-day price direction (up / down) from technical indicators
- **Data:** daily AAPL prices (open, high, low, close, volume) from 2020-01-01 to 2024-01-01, downloaded with [yfinance](https://pypi.org/project/yfinance/)
- **Model:** XGBoost classifier (a Random Forest was tried first)
- **Evaluation:** accuracy on a held-out test year, plus a backtest against buy-and-hold

## Tech stack

Python · pandas · XGBoost · scikit-learn · yfinance · matplotlib · Google Colab

## Method

### 1. Feature engineering

I built 14 features from the daily price and volume data:

| Type | Features |
| --- | --- |
| Returns | `returns`, `ret_lag1`, `rolling_return_5` |
| Trend | `ma_5`, `ma_10`, `ma_20`, `ma_50`, `price_to_ma20`, `macd` |
| Momentum | `momentum`, `rsi`, `rsi_lag1` |
| Risk / volume | `volatility`, `volume_change` |

### 2. Target

`target = 1` if tomorrow's close is higher than today's close, otherwise `0`.

### 3. Train / test split

The split is **by date, not random**, so the model never trains on future data:

- **Train:** 2020 – 2022
- **Test:** 2023

### 4. Backtest

Strategy: hold the stock on days the model predicts "up" and stay in cash otherwise. Daily strategy returns = `prediction × market return`, compounded over the test year.

## Results

| Metric | Value |
| --- | --- |
| Test accuracy (2023) | 53.2% |
| Buy-and-hold growth (2023) | 1.49× |
| Model strategy growth (2023) | 1.10× |

Most important features: `rsi_lag1`, `volume_change`, `price_to_ma20`.

<!-- Add your backtest chart here: drag the image into GitHub's editor, or save it as images/backtest.png and use: ![Backtest](images/backtest.png) -->

### What the results mean

Accuracy is only slightly above 50%, and the strategy **underperformed buy-and-hold** in 2023, a strong year for AAPL. This is a common result: daily stock movements are very noisy and hard to predict from price-based indicators alone.

## Limitations

- One stock and one test year only
- No transaction costs or slippage in the backtest
- Hyperparameters not tuned (grid search is prepared but not run)

## Next steps

- Walk-forward validation over several years
- Add transaction costs to the backtest
- Try more stocks and extra data, such as market index or news sentiment
- Tune hyperparameters and compare with other models (e.g. LSTM)

## How to run

1. Open `trading_model_final.ipynb` in [Google Colab](https://colab.research.google.com/) or Jupyter.
2. Install the dependencies:
   ```bash
   pip install yfinance pandas xgboost scikit-learn matplotlib
   ```
3. Run all cells.

## Author

**Thant Nyi Nyi Thaw**, MSc Artificial Intelligence student, University of East London
[LinkedIn](https://www.linkedin.com/in/thantnyinyi273) · [GitHub](https://github.com/ThantNyi)
