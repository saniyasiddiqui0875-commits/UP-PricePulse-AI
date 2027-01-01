
import pandas as pd

from src.utils.paths import REPORTS_DIR

records = [
    ["Rural", "Seasonal Naive", 5.1970, 6.7498],
    ["Rural", "Original SARIMA", 4.3151, 5.6329],
    ["Rural", "Differenced SARIMA", 5.1617, 7.4581],

    ["Urban", "Seasonal Naive", 5.0956, 6.6613],
    ["Urban", "Original SARIMA", 3.7941, 5.0283],
    ["Urban", "Differenced SARIMA", 4.8797, 6.9703],
]

# Original XGBoost results
xgb_results = pd.read_csv(
    REPORTS_DIR / "xgboost_metrics.csv"
)

for _, row in xgb_results.iterrows():
    records.append([
        row["sector"],
        "Original XGBoost",
        row["MAE"],
        row["RMSE"]
    ])

# Tuned XGBoost results
tuned_results = pd.read_csv(
    REPORTS_DIR / "tuned_xgboost_metrics.csv"
)

for _, row in tuned_results.iterrows():
    records.append([
        row["sector"],
        "Tuned XGBoost",
        row["MAE"],
        row["RMSE"]
    ])

results = pd.DataFrame(
    records,
    columns=["Sector", "Model", "MAE", "RMSE"]
)

results = results.sort_values(
    ["Sector", "MAE"]
)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

results.to_csv(
    REPORTS_DIR / "forecast_model_comparison.csv",
    index=False
)

print("\nFINAL FORECAST MODEL COMPARISON")
print("=" * 70)
print(results.to_string(index=False))

print("\nBEST MODEL BY SECTOR")
print("=" * 70)

best_models = results.loc[
    results.groupby("Sector")["MAE"].idxmin()
]

print(best_models.to_string(index=False))

print("\nComparison saved successfully.")
