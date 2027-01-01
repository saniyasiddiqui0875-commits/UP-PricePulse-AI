
import pandas as pd
import numpy as np

from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

SPLIT_DATE = "2023-10-01"

ORDER = (1, 1, 2)
SEASONAL_ORDER = (0, 1, 1, 12)

all_results = []
metrics = []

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
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(disp=False, maxiter=300)

    forecast = fitted.get_forecast(
        steps=len(test)
    ).predicted_mean

    valid = test.notna() & forecast.notna()

    actual = test[valid]
    predicted = forecast[valid]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    all_results.append(pd.DataFrame({
        "date": actual.index,
        "sector": sector.title(),
        "actual_inflation": actual.values,
        "forecast_inflation": predicted.values
    }))

    metrics.append({
        "sector": sector.title(),
        "MAE": mae,
        "RMSE": rmse,
        "AIC": fitted.aic,
        "converged": fitted.mle_retvals.get("converged")
    })

    print(f"\n{sector.upper()} SELECTED SARIMA")
    print("-" * 40)
    print("Evaluated forecasts:", len(actual))
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("AIC:", round(fitted.aic, 4))
    print("Converged:", fitted.mle_retvals.get("converged"))

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

pd.concat(all_results, ignore_index=True).to_csv(
    REPORTS_DIR / "selected_sarima_forecasts.csv",
    index=False
)

pd.DataFrame(metrics).to_csv(
    REPORTS_DIR / "selected_sarima_metrics.csv",
    index=False
)

print("\nSelected SARIMA evaluation completed.")
