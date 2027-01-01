
import pandas as pd
from pathlib import Path

from src.utils.paths import REPORTS_DIR

FILES = {
    "Seasonal Naive": "seasonal_naive_metrics.csv",
    "SARIMA": "selected_sarima_metrics.csv",
    "Original XGBoost": "xgboost_metrics.csv",
    "Tuned XGBoost": "tuned_xgboost_metrics.csv",
    "LSTM": "lstm_model_comparison.csv",
}


def main():

    results = []

    for model, filename in FILES.items():

        path = REPORTS_DIR / filename

        if not path.exists():
            print(f"Missing file: {filename}")
            continue

        df = pd.read_csv(path)

        df["Model"] = model
        results.append(df)

    if not results:
        print("No model results found.")
        return

    comparison = pd.concat(results, ignore_index=True)

    comparison.columns = [
        col.strip().lower().replace(" ", "_")
        for col in comparison.columns
    ]

    comparison = comparison.rename(
        columns={"sector": "sector", "observations": "observations"}
    )

    comparison = comparison[
        ["sector", "model", "observations", "mae", "rmse"]
    ]

    comparison = comparison.sort_values(
        ["sector", "mae"]
    )

    output_path = REPORTS_DIR / "all_forecast_model_comparison.csv"

    comparison.to_csv(output_path, index=False)

    print("\nFINAL FORECAST MODEL COMPARISON")
    print("=" * 65)
    print(comparison.to_string(index=False))

    print("\nSaved:", output_path)


if __name__ == "__main__":
    main()
