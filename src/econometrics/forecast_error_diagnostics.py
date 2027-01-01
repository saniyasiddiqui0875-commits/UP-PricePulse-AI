
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import skew, kurtosis
from statsmodels.stats.diagnostic import acorr_ljungbox

from src.utils.paths import REPORTS_DIR


def analyse_forecast_errors(file_path, sector, model_name):

    df = pd.read_csv(file_path)

    df["sector"] = df["sector"].str.strip()

    df = df[
        df["sector"].str.lower() == sector.lower()
    ].copy()

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date")

    if len(df) != 27:
        raise ValueError(
            f"{sector}: Expected 27 test observations, "
            f"but found {len(df)}."
        )

    # Forecast error = Actual - Forecast
    df["error"] = (
        df["actual_inflation"] -
        df["forecast_inflation"]
    )

    errors = df["error"].dropna()

    if len(errors) != 27:
        raise ValueError(
            f"{sector}: Expected 27 valid errors, "
            f"but found {len(errors)}."
        )

    # Ljung-Box serial correlation test
    lb = acorr_ljungbox(
        errors,
        lags=[6, 12],
        return_df=True
    )

    results = {
        "Sector": sector,
        "Model": model_name,
        "Observations": len(errors),
        "Mean_Error": errors.mean(),
        "MAE": np.mean(np.abs(errors)),
        "RMSE": np.sqrt(np.mean(errors ** 2)),
        "Error_SD": errors.std(),
        "Skewness": skew(errors),
        "Excess_Kurtosis": kurtosis(errors),
        "Ljung_Box_p_6": lb.loc[6, "lb_pvalue"],
        "Ljung_Box_p_12": lb.loc[12, "lb_pvalue"]
    }

    print(f"\n{sector.upper()} — {model_name}")
    print("-" * 55)

    for key, value in results.items():

        if key not in ["Sector", "Model"]:
            print(f"{key}: {value:.6f}")

    # Forecast error plot
    plt.figure(figsize=(10, 5))

    plt.plot(
        df["date"],
        df["error"],
        marker="o",
        label="Forecast Error"
    )

    plt.axhline(
        0,
        linestyle="--",
        linewidth=1,
        label="Zero Error"
    )

    plt.title(
        f"{sector} Forecast Errors — {model_name}"
    )

    plt.xlabel("Date")
    plt.ylabel("Error (Actual - Forecast)")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()

    plot_path = REPORTS_DIR / (
        f"{sector.lower()}_forecast_errors.png"
    )

    plt.savefig(plot_path, dpi=300)
    plt.close()

    print("Plot saved:", plot_path)

    return results


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Correct model files
    rural_file = REPORTS_DIR / "xgboost_forecasts.csv"
    urban_file = REPORTS_DIR / "sarima_forecasts.csv"

    rural_results = analyse_forecast_errors(
        rural_file,
        "Rural",
        "Original XGBoost"
    )

    urban_results = analyse_forecast_errors(
        urban_file,
        "Urban",
        "Original SARIMA"
    )

    summary = pd.DataFrame([
        rural_results,
        urban_results
    ])

    output = REPORTS_DIR / "forecast_error_diagnostics.csv"

    summary.to_csv(output, index=False)

    print("\nFINAL FORECAST ERROR DIAGNOSTICS")
    print("=" * 65)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
