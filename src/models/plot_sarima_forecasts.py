import pandas as pd
import matplotlib.pyplot as plt

from src.utils.paths import REPORTS_DIR

df = pd.read_csv(
    REPORTS_DIR / "sarima_forecasts.csv",
    parse_dates=["date"]
)

for sector in ["Rural", "Urban"]:

    sector_df = df[df["sector"] == sector]

    plt.figure(figsize=(12, 5))

    plt.plot(
        sector_df["date"],
        sector_df["actual_inflation"],
        label="Actual Inflation",
        marker="o"
    )

    plt.plot(
        sector_df["date"],
        sector_df["forecast_inflation"],
        label="SARIMA Forecast",
        linestyle="--",
        marker="o"
    )

    plt.title(f"{sector} Food Inflation: Actual vs SARIMA Forecast")
    plt.xlabel("Month")
    plt.ylabel("Year-on-Year Inflation (%)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = REPORTS_DIR / f"{sector.lower()}_sarima_forecast.png"

    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")

print("\nForecast visualisations completed.")