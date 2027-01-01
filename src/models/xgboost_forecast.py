
import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

SPLIT_DATE = pd.Timestamp("2023-10-01")

LAGS = [1, 2, 3, 6, 12]
WINDOWS = [3, 6, 12]

all_forecasts = []
all_metrics = []

for sector in ["rural", "urban"]:

    # Load prepared training features
    feature_file = (
        PROCESSED_DATA_DIR / f"{sector}_xgboost_data.csv"
    )

    features_df = pd.read_csv(
        feature_file, parse_dates=["date"]
    ).set_index("date")

    train = features_df.loc[
        features_df.index < SPLIT_DATE
    ]

    test = features_df.loc[
        features_df.index >= SPLIT_DATE
    ]

    X_train = train.drop(columns=["inflation"])
    y_train = train["inflation"]

    # Train model
    model = xgb.XGBRegressor(
        n_estimators=300,
        max_depth=2,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Load complete historical series for recursive forecasting
    raw_file = (
        PROCESSED_DATA_DIR /
        f"{sector}_forecasting_data.csv"
    )

    raw_df = pd.read_csv(
        raw_file, parse_dates=["date"]
    )

    history = raw_df.set_index("date")["inflation"].copy()
    history = history.asfreq("MS")

    predictions = []

    for date in test.index:

        row = {}

        # Lag features
        for lag in LAGS:
            previous_date = date - pd.DateOffset(months=lag)
            row[f"lag_{lag}"] = history.get(previous_date, np.nan)

        # Rolling features using past observations only
        previous_values = history.loc[
            : date - pd.DateOffset(months=1)
        ]

        for window in WINDOWS:
            recent = previous_values.tail(window)

            row[f"rolling_mean_{window}"] = (
                recent.mean() if len(recent) == window else np.nan
            )

            row[f"rolling_std_{window}"] = (
                recent.std() if len(recent) == window else np.nan
            )

        row["month"] = date.month
        row["quarter"] = date.quarter

        X_future = pd.DataFrame([row], index=[date])
        X_future = X_future[X_train.columns]

        prediction = model.predict(X_future)[0]

        predictions.append(prediction)

        # Append prediction, never actual test inflation
        history.loc[date] = prediction

    actual = test["inflation"].values
    predicted = np.array(predictions)

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    all_forecasts.append(pd.DataFrame({
        "date": test.index,
        "sector": sector.title(),
        "actual_inflation": actual,
        "forecast_inflation": predicted
    }))

    all_metrics.append({
        "sector": sector.title(),
        "MAE": mae,
        "RMSE": rmse
    })

    print(f"\n{sector.upper()} XGBOOST RESULTS")
    print("-" * 40)
    print("Training observations:", len(train))
    print("Evaluated forecasts:", len(test))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

pd.concat(
    all_forecasts, ignore_index=True
).to_csv(
    REPORTS_DIR / "xgboost_forecasts.csv",
    index=False
)

pd.DataFrame(all_metrics).to_csv(
    REPORTS_DIR / "xgboost_metrics.csv",
    index=False
)

print("\nXGBoost forecasting completed.")
