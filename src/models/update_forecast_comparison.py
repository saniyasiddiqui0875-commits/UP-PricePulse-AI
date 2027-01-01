
import pandas as pd

from src.utils.paths import REPORTS_DIR

comparison_path = REPORTS_DIR / "forecast_model_comparison.csv"
lstm_path = REPORTS_DIR / "lstm_model_comparison.csv"

# Load existing model comparison
comparison = pd.read_csv(comparison_path)

# Load LSTM results
lstm = pd.read_csv(lstm_path)

# Standardise column names
lstm.columns = [
    col.strip().lower() for col in lstm.columns
]

# Add model name
lstm["Model"] = "LSTM"

# Keep the required columns
lstm = lstm.rename(columns={
    "sector": "Sector",
    "mae": "MAE",
    "rmse": "RMSE"
})

lstm = lstm[["Sector", "Model", "MAE", "RMSE"]]

# Remove any previously added LSTM rows
comparison = comparison[comparison["Model"] != "LSTM"]

# Combine all models
final_comparison = pd.concat(
    [comparison, lstm],
    ignore_index=True
)

# Sort by sector and MAE
final_comparison = final_comparison.sort_values(
    ["Sector", "MAE"]
).reset_index(drop=True)

# Save updated comparison
final_comparison.to_csv(comparison_path, index=False)

print("\nUPDATED FORECAST MODEL COMPARISON")
print("=" * 60)
print(final_comparison.to_string(index=False))

print("\nTotal model results:", len(final_comparison))
print("Saved:", comparison_path)
