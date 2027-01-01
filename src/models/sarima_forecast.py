import warnings
import pandas as pd
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

warnings.filterwarnings("ignore")

SPLIT_DATE = "2023-10-01"

# Fixed specification for a transparent initial benchmark
ORDER = (1, 0, 0)
SEASONAL_ORDER = (1, 0, 0, 12)

all_results = []

for sector in ["rural", "urban"]:

    df = pd.read_csv(
        PROCESSED_DATA_DIR / f"{sector}_forecasting_data.csv",
        parse_dates=["date"]
    )

    df = df.set_index("date").asfreq("MS")

    train = df.loc[df.index < SPLIT_DATE, "inflation"]
    test = df.loc[df.index >= SPLIT_DATE, "inflation"]

    model = SARIMAX(
        train,
        order=ORDER,
        seasonal_order=SEASONAL_ORDER,
        trend="c",
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted_model = model.fit(disp=False)

    forecast = fitted_model.get_forecast(
        steps=len(test)
    ).predicted_mean

    valid = test.notna() & forecast.notna()

    actual = test[valid]
    predicted = forecast[valid]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    results = pd.DataFrame({
        "date": actual.index,
        "sector": sector.title(),
        "actual_inflation": actual.values,
        "forecast_inflation": predicted.values
    })

    all_results.append(results)

    print(f"\n{sector.upper()} SARIMA RESULTS")
    print("-" * 40)
    print("Evaluated forecasts:", len(actual))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("AIC:", round(fitted_model.aic, 4))
    print("Model convergence:", fitted_model.mle_retvals.get("converged"))

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

final_results = pd.concat(all_results, ignore_index=True)

final_results.to_csv(
    REPORTS_DIR / "sarima_forecasts.csv",
    index=False
)

print("\nSARIMA forecasts saved successfully.")