import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)

all_results = []

split_date = pd.Timestamp("2023-10-01")

for sector in ["rural", "urban"]:

    file_path = (
        PROCESSED_DATA_DIR /
        f"{sector}_forecasting_data.csv"
    )

    df = pd.read_csv(file_path, parse_dates=["date"])
    df = df.set_index("date").asfreq("MS")

    train = df.loc[df.index < split_date, "inflation"]
    test = df.loc[df.index >= split_date, "inflation"]

    # Use the latest available training value
    # for each calendar month.
    predictions = []

    for date in test.index:
        same_month = train[
            train.index.month == date.month
        ].dropna()

        if same_month.empty:
            predictions.append(np.nan)
        else:
            predictions.append(same_month.iloc[-1])

    predictions = pd.Series(
        predictions,
        index=test.index
    )

    valid = test.notna() & predictions.notna()

    actual = test[valid]
    predicted = predictions[valid]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    results = pd.DataFrame({
        "date": actual.index,
        "sector": sector.title(),
        "actual_inflation": actual.values,
        "forecast_inflation": predicted.values
    })

    all_results.append(results)

    print(f"\n{sector.upper()} SEASONAL NAIVE RESULTS")
    print("-" * 40)
    print("Evaluated forecasts:", len(actual))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

final_results = pd.concat(all_results, ignore_index=True)

final_results.to_csv(
    REPORTS_DIR / "seasonal_naive_forecasts.csv",
    index=False
)

print("\nForecast results saved successfully.")