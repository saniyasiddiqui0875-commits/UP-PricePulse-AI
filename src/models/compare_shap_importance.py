
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.paths import REPORTS_DIR

rural = pd.read_csv(
    REPORTS_DIR / "rural_xgboost_shap_importance.csv"
)

urban = pd.read_csv(
    REPORTS_DIR / "urban_xgboost_shap_importance.csv"
)

comparison = rural.merge(
    urban,
    on="feature",
    suffixes=("_rural", "_urban")
)

comparison["difference_urban_minus_rural"] = (
    comparison["mean_absolute_shap_urban"]
    - comparison["mean_absolute_shap_rural"]
)

comparison = comparison.sort_values(
    "mean_absolute_shap_rural",
    ascending=False
)

comparison.to_csv(
    REPORTS_DIR / "rural_urban_shap_comparison.csv",
    index=False
)

# Plot comparison
plot_data = comparison.set_index("feature")[
    ["mean_absolute_shap_rural", "mean_absolute_shap_urban"]
]

plot_data.columns = ["Rural", "Urban"]

ax = plot_data.plot(
    kind="bar",
    figsize=(13, 6),
    width=0.8
)

ax.set_title(
    "Rural–Urban XGBoost Feature Importance Comparison"
)
ax.set_xlabel("Features")
ax.set_ylabel("Mean Absolute SHAP Value")
ax.legend(title="Sector")
ax.grid(axis="y", alpha=0.25)

plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    REPORTS_DIR / "rural_urban_shap_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nRURAL–URBAN SHAP COMPARISON")
print("=" * 65)
print(comparison.to_string(index=False))

print("\nSaved:")
print("reports/rural_urban_shap_comparison.csv")
print("reports/rural_urban_shap_comparison.png")
