
import warnings
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

warnings.filterwarnings("ignore")

SPLIT_DATE = "2023-10-01"

CANDIDATE_MODELS = [
    ((1, 0, 0), (1, 0, 0, 12)),
    ((1, 1, 1), (1, 1, 1, 12)),
    ((2, 1, 1), (1, 1, 0, 12)),
    ((1, 1, 2), (0, 1, 1, 12)),
]

all_results = []

for sector in ["rural", "urban"]:

    df = pd.read_csv(
        PROCESSED_DATA_DIR / f"{sector}_forecasting_data.csv",
        parse_dates=["date"]
    )

    df = df.set_index("date").asfreq("MS")

    train = df.loc[df.index < SPLIT_DATE, "inflation"]

    print(f"\n{sector.upper()} SARIMA MODEL COMPARISON")
    print("-" * 55)

    for order, seasonal_order in CANDIDATE_MODELS:

        try:
            model = SARIMAX(
                train,
                order=order,
                seasonal_order=seasonal_order,
                trend="c",
                enforce_stationarity=False,
                enforce_invertibility=False
            )

            fitted = model.fit(disp=False, maxiter=300)

            converged = fitted.mle_retvals.get("converged", False)

            result = {
                "sector": sector.title(),
                "order": str(order),
                "seasonal_order": str(seasonal_order),
                "AIC": fitted.aic,
                "BIC": fitted.bic,
                "converged": converged
            }

            all_results.append(result)

            print(
                f"ARIMA{order} x {seasonal_order} | "
                f"AIC: {fitted.aic:.3f} | "
                f"BIC: {fitted.bic:.3f} | "
                f"Converged: {converged}"
            )

        except Exception as error:
            print(f"Model failed: {order}, {seasonal_order}")
            print("Reason:", error)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    REPORTS_DIR / "sarima_model_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON COMPLETED")
print("Saved: reports/sarima_model_comparison.csv")
