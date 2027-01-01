import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.stats.diagnostic import acorr_ljungbox
from src.utils.paths import REPORTS_DIR

df = pd.read_csv(
    REPORTS_DIR / "sarima_forecasts.csv",
    parse_dates=["date"]
)

for sector in ["Rural", "Urban"]:

    sector_df = df[df["sector"] == sector].copy()

    residuals = (
        sector_df["actual_inflation"]
        - sector_df["forecast_inflation"]
    )

    lb_result = acorr_ljungbox(
        residuals,
        lags=[6, 12],
        return_df=True
    )

    print(f"\n{sector.upper()} SARIMA RESIDUAL DIAGNOSTICS")
    print("-" * 45)
    print("Residual mean:", round(residuals.mean(), 4))
    print("Residual standard deviation:", round(residuals.std(), 4))
    print("\nLjung-Box test:")
    print(lb_result)

    plt.figure(figsize=(12, 4))

    plt.plot(
        sector_df["date"],
        residuals,
        marker="o"
    )

    plt.axhline(0, linestyle="--")
    plt.title(f"{sector} SARIMA Forecast Residuals")
    plt.xlabel("Month")
    plt.ylabel("Forecast Error")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    output_path = (
        REPORTS_DIR /
        f"{sector.lower()}_sarima_residuals.png"
    )

    plt.savefig(output_path, dpi=300)
    plt.close()

    print("Saved:", output_path)

print("\nSARIMA residual diagnostics completed.")