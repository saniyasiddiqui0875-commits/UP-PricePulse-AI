
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.paths import REPORTS_DIR


FILES = {
    "Rural": "xgboost_forecasts.csv",
    "Urban": "selected_sarima_forecasts.csv"
}


def main():

    for sector, filename in FILES.items():

        df = pd.read_csv(REPORTS_DIR / filename)

        df = df[
            df["sector"].str.lower() == sector.lower()
        ].copy()

        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date")

        plt.figure(figsize=(12, 6))

        plt.plot(
            df["date"],
            df["actual_inflation"],
            marker="o",
            label="Actual Inflation"
        )

        plt.plot(
            df["date"],
            df["forecast_inflation"],
            marker="s",
            linestyle="--",
            label="Forecast Inflation"
        )

        plt.axhline(0, linestyle=":", linewidth=1)

        plt.title(
            f"{sector} Food Inflation: Actual vs Predicted"
        )

        plt.xlabel("Date")
        plt.ylabel("Year-on-Year Inflation (%)")

        plt.legend()
        plt.xticks(rotation=45)
        plt.grid(alpha=0.25)
        plt.tight_layout()

        output = REPORTS_DIR / (
            f"{sector.lower()}_actual_vs_predicted.png"
        )

        plt.savefig(output, dpi=300)
        plt.close()

        print("Saved:", output)


if __name__ == "__main__":
    main()
