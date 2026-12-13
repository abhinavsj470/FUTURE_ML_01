# Sales & Demand Forecasting System

A machine learning forecasting system built with Python to predict future daily sales from historical business data and translate predictions into actionable business insights.

## Overview

Businesses rely on accurate demand forecasts to make informed operational and financial decisions. This project implements an end-to-end time-series forecasting pipeline that cleans historical data, engineers calendar and momentum features, validates predictions against holdout data, and generates visual forecasts with uncertainty bands.

## Features

- **Data Preparation & Cleaning:** Enforces a continuous daily calendar, handles missing values via time-weighted interpolation, and caps extreme outliers.
- **Time-Based Feature Engineering:** Extracts cyclical yearly and weekly seasonality (`sin`/`cos` transforms), day-of-week/weekend indicators, lag features (`1, 7, 14, 28` days), and rolling averages/volatility (`7, 14, 30` days).
- **Forecasting & Validation:** Uses `HistGradientBoostingRegressor` with a 30-day holdout validation split evaluated using **MAE**, **RMSE**, and **MAPE**.
- **Business-Ready Visualization:** Generates a clear chart (`sales_forecast.png`) showing actual historical sales, holdout validation accuracy, a 30-day future forecast, and an 80% confidence range.

## Tech Stack

- **Python 3.10+**
- **Pandas & NumPy** – Data cleaning, aggregation, and feature engineering
- **Scikit-learn** – Gradient boosting regression and error metrics
- **Matplotlib** – Forecast visualization

## Installation

Install the required dependencies using `pip`:

```bash
pip install numpy pandas matplotlib scikit-learn
```

## Usage

1. **Run with built-in sample retail data:**
   ```bash
   python sales.py
   ```
2. **Run with your own CSV dataset:**
   Update the `load_sales_data()` call in `sales.py` with your file path and column names:
   ```python
   df = load_sales_data("your_sales_data.csv", date_col="Order Date", sales_col="Sales")
   ```
   *(Compatible with datasets such as the Kaggle Superstore Sales dataset, Kaggle Store Sales dataset, or UCI Online Retail dataset.)*

### Outputs
- **Console Summary:** Prints holdout error metrics (`MAE`, `RMSE`, `MAPE %`), total projected 30-day sales, average daily sales, and a 7-day preview table.
- **`sales_forecast.png`:** Saved chart comparing historical performance against the 30-day forecast and 80% prediction range.

## Business Interpretation & Planning

### What the Forecast Means
- **Expected Demand (Green Line):** Represents the most likely daily sales over the next 30 days based on long-term growth trends, weekly/seasonal patterns, and recent momentum.
- **80% Forecast Range (Shaded Band):** Captures realistic best- and worst-case demand scenarios, widening over time to reflect increased uncertainty further into the future.

### How a Business Can Use It
- **Inventory Management:** Increase stock orders ahead of projected peaks and maintain safety stock closer to the upper forecast band to prevent stockouts while avoiding excess holding costs.
- **Staffing & Operations:** Align shift schedules and fulfillment capacity with forecasted high-volume days (e.g., weekends or seasonal surges) and reduce idle labor during slower periods.
- **Cash Flow & Marketing:** Plan supplier payments and working capital around expected revenue inflows, and schedule targeted promotions during projected dips in demand.
