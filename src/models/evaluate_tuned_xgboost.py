
import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

SPLIT_DATE = pd.Timestamp("2023-10-01")

BEST_PARAMS = {
    "rural": {
        "n_estimators": 200,
        "max_depth": 2,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    },
    "urban": {
        "n_estimators": 100,
        "max_depth": 2,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8
    }
}

FEATURE_COLUMNS = [
    "lag_1", "lag_2", "lag_3", "lag_6", "lag_12",
    "rolling_mean_3", "rolling_mean_6", "rolling_mean_12",
    "rolling_std_3", "rolling_std_6", "rolling_std_12",
    "month", "quarter"
]


def create_features(history, date):
    values = history.loc[:date - pd.offsets.MonthBegin(1)]

    features = {}

    for lag in [1, 2, 3, 6, 12]:
        lag_date = date - pd.DateOffset(months=lag)
        features[f"lag_{lag}"] = values.get(lag_date, np.nan)

    for window in [3, 6, 12]:
        recent = values.tail(window)

        features[f"rolling_mean_{window}"] = (
            recent.mean() if len(recent) == window else np.nan
        )

        features[f"rolling_std_{window}"] = (
            recent.std() if len(recent) == window else np.nan
        )

    features["month"] = date.month
    features["quarter"] = date.quarter

    return pd.DataFrame([features], columns=FEATURE_COLUMNS)


all_results = []

for sector in ["rural", "urban"]:

    df = pd.read_csv(
        PROCESSED_DATA_DIR / f"{sector}_xgboost_data.csv",
        parse_dates=["date"]
    ).set_index("date").sort_index()

    raw = pd.read_csv(
        PROCESSED_DATA_DIR / f"{sector}_forecasting_data.csv",
        parse_dates=["date"]
    )

    raw = raw.set_index("date").sort_index()

    train = df.loc[df.index < SPLIT_DATE]
    test = df.loc[df.index >= SPLIT_DATE]

    X_train = train[FEATURE_COLUMNS]
    y_train = train["inflation"]

    model = xgb.XGBRegressor(
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        **BEST_PARAMS[sector]
    )

    model.fit(X_train, y_train)

    history = raw["inflation"].copy()
    predictions = []

    for date in test.index:

        X_future = create_features(history, date)

        prediction = model.predict(X_future)[0]

        predictions.append({
            "date": date,
            "sector": sector.title(),
            "actual": history.get(date, np.nan),
            "predicted": prediction
        })

        history.loc[date] = prediction

    forecast_df = pd.DataFrame(predictions)

    valid = forecast_df.dropna(subset=["actual"])

    mae = mean_absolute_error(
        valid["actual"], valid["predicted"]
    )

    rmse = np.sqrt(mean_squared_error(
        valid["actual"], valid["predicted"]
    ))

    all_results.append({
        "sector": sector.title(),
        "model": "Tuned XGBoost",
        "observations": len(valid),
        "MAE": mae,
        "RMSE": rmse
    })

    print(f"\n{sector.upper()} TUNED XGBOOST")
    print("-" * 40)
    print("Parameters:", BEST_PARAMS[sector])
    print("Evaluated forecasts:", len(valid))
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    forecast_df.to_csv(
        REPORTS_DIR / f"{sector}_tuned_xgboost_forecasts.csv",
        index=False
    )

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    REPORTS_DIR / "tuned_xgboost_metrics.csv",
    index=False
)

print("\nTUNED XGBOOST EVALUATION COMPLETED")
print(results_df.to_string(index=False))
