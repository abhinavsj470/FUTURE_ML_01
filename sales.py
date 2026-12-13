import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load or generate historical daily sales data
def load_sales_data(csv_path: str | None = None, date_col: str = "Order Date", sales_col: str = "Sales") -> pd.DataFrame:
    if csv_path:
        df = pd.read_csv(csv_path)
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
        df[sales_col] = pd.to_numeric(df[sales_col], errors="coerce")
        df = df.dropna(subset=[date_col, sales_col])
        daily = (
            df.groupby(pd.Grouper(key=date_col, freq="D"))[sales_col]
            .sum()
            .reset_index()
            .rename(columns={date_col: "date", sales_col: "sales"})
        )
    else:
        rng = np.random.default_rng(42)
        dates = pd.date_range("2024-01-01", "2026-12-12", freq="D")
        t = np.arange(len(dates))
        trend = 1200 + 0.8 * t
        yearly = 320 * np.sin(2 * np.pi * t / 365.25)
        weekly = np.where(dates.day_of_week >= 4, 260, -80)  # Fri-Sat weekend lift
        noise = rng.normal(0, 110, size=len(dates))
        sales = np.clip(trend + yearly + weekly + noise, 200, None)
        daily = pd.DataFrame({"date": dates, "sales": sales})

    # Enforce continuous daily calendar and handle missing/outlier values
    full_idx = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
    daily = daily.set_index("date").reindex(full_idx)
    daily["sales"] = daily["sales"].interpolate(method="time").bfill().ffill()

    q_low, q_high = daily["sales"].quantile([0.005, 0.995])
    daily["sales"] = daily["sales"].clip(q_low, q_high)
    return daily.rename_axis("date").reset_index()

# 2. Time-based, lag, and rolling feature engineering
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = out["date"]
    out["t"] = np.arange(len(out))
    out["day_of_week"] = d.dt.dayofweek
    out["day_of_month"] = d.dt.day
    out["month"] = d.dt.month
    out["is_weekend"] = (out["day_of_week"] >= 4).astype(int)
    out["sin_year"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    out["cos_year"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    out["sin_week"] = np.sin(2 * np.pi * out["day_of_week"] / 7)
    out["cos_week"] = np.cos(2 * np.pi * out["day_of_week"] / 7)

    for lag in [1, 7, 14, 28]:
        out[f"lag_{lag}"] = out["sales"].shift(lag)

    shifted = out["sales"].shift(1)
    for win in [7, 14, 30]:
        out[f"roll_mean_{win}"] = shifted.rolling(win, min_periods=1).mean()
        out[f"roll_std_{win}"] = shifted.rolling(win, min_periods=1).std().fillna(0)
    return out

# 3. Train, evaluate, and forecast next 30 days recursively
def run_forecast(df: pd.DataFrame, horizon: int = 30, test_days: int = 30):
    feat = make_features(df).dropna().reset_index(drop=True)
    feature_cols = [c for c in feat.columns if c not in ("date", "sales")]

    train = feat.iloc[:-test_days]
    test = feat.iloc[-test_days:]

    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_depth=6, random_state=42)
    model.fit(train[feature_cols], train["sales"])

    test_pred = model.predict(test[feature_cols])
    mae = mean_absolute_error(test["sales"], test_pred)
    rmse = np.sqrt(mean_squared_error(test["sales"], test_pred))
    mape = np.mean(np.abs((test["sales"] - test_pred) / np.maximum(test["sales"], 1e-6))) * 100

    # Residual std for uncertainty band
    resid_std = np.std(test["sales"].values - test_pred)

    # Recursive multi-step forecast
    history = df[["date", "sales"]].copy()
    future_rows = []
    last_date = history["date"].max()

    for step in range(1, horizon + 1):
        next_date = last_date + pd.Timedelta(days=step)
        temp = pd.concat([history, pd.DataFrame({"date": [next_date], "sales": [np.nan]})], ignore_index=True)
        temp_feat = make_features(temp)
        row_feat = temp_feat.iloc[[-1]]

        # Fill any missing lags from prior predictions
        for col in feature_cols:
            if pd.isna(row_feat[col].iloc[0]):
                if col.startswith("lag_"):
                    k = int(col.split("_")[1])
                    idx = len(temp) - 1 - k
                    row_feat[col] = temp["sales"].iloc[idx] if idx >= 0 else history["sales"].mean()
                elif col.startswith("roll_mean_"):
                    w = int(col.split("_")[2])
                    row_feat[col] = temp["sales"].iloc[:-1].tail(w).mean()
                elif col.startswith("roll_std_"):
                    w = int(col.split("_")[2])
                    row_feat[col] = temp["sales"].iloc[:-1].tail(w).std()

        pred = float(model.predict(row_feat[feature_cols])[0])
        pred = max(pred, 0.0)
        history.loc[len(history) - 1, "sales"] = pred
        band = 1.28 * resid_std * np.sqrt(step / 7.0)  # ~80% band widening over horizon
        future_rows.append({
            "date": next_date,
            "forecast": pred,
            "lower_80": max(0.0, pred - band),
            "upper_80": pred + band,
        })

    forecast_df = pd.DataFrame(future_rows)
    metrics = {"MAE": round(mae, 2), "RMSE": round(rmse, 2), "MAPE_%": round(mape, 2)}
    return test.assign(pred=test_pred), forecast_df, metrics

# 4. Business-friendly visualization
def plot_results(history_df: pd.DataFrame, test_df: pd.DataFrame, forecast_df: pd.DataFrame, metrics: dict):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(11, 5))

    recent = history_df.tail(120)
    ax.plot(recent["date"], recent["sales"], label="Actual Sales", color="#1f2937", linewidth=1.8)
    ax.plot(test_df["date"], test_df["pred"], label="Holdout Validation", color="#2563eb", linestyle="--", linewidth=1.8)
    ax.plot(forecast_df["date"], forecast_df["forecast"], label="30-Day Forecast", color="#059669", linewidth=2.2)
    ax.fill_between(
        forecast_df["date"],
        forecast_df["lower_80"],
        forecast_df["upper_80"],
        color="#059669",
        alpha=0.18,
        label="80% Forecast Range",
    )

    ax.set_title(
        f"Sales Forecast & Holdout Check | MAE: {metrics['MAE']} | RMSE: {metrics['RMSE']} | MAPE: {metrics['MAPE_%']}%",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Date")
    ax.set_ylabel("Daily Sales")
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig("sales_forecast.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    df = load_sales_data()  # Pass load_sales_data("your_sales.csv") to use a CSV
    test_df, forecast_df, metrics = run_forecast(df, horizon=30, test_days=30)
    plot_results(df, test_df, forecast_df, metrics)

    total_30d = forecast_df["forecast"].sum()
    avg_daily = forecast_df["forecast"].mean()
    print(f"Metrics: {metrics}")
    print(f"Next 30-Day Projected Sales: {total_30d:,.0f} (Avg/day: {avg_daily:,.0f})")
    print(forecast_df.head(7).to_string(index=False))