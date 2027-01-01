
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.paths import REPORTS_DIR

# Load comparison data
df = pd.read_csv(
    REPORTS_DIR / "forecast_model_comparison.csv"
)

# Plot MAE
for sector in ["Rural", "Urban"]:

    sector_df = df[df["Sector"] == sector].sort_values("MAE")

    plt.figure(figsize=(10, 5))

    bars = plt.barh(
        sector_df["Model"],
        sector_df["MAE"]
    )

    plt.xlabel("Mean Absolute Error (MAE)")
    plt.ylabel("Forecasting Model")
    plt.title(f"{sector} Food Inflation: Model Comparison")

    plt.gca().invert_yaxis()

    for bar in bars:
        width = bar.get_width()
        plt.text(
            width + 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{width:.2f}",
            va="center"
        )

    plt.tight_layout()

    output = REPORTS_DIR / f"{sector.lower()}_model_comparison.png"

    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    print("Saved:", output)

print("\nForecast comparison charts generated successfully.")
