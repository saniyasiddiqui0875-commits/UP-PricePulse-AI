
import pandas as pd

from src.utils.paths import EXTERNAL_DATA_DIR

weights = [
    ["Cereals and Products", "1.1.01", 12.35, 6.59],
    ["Meat and Fish", "1.1.02", 4.38, 2.73],
    ["Egg", "1.1.03", 0.49, 0.36],
    ["Milk and Products", "1.1.04", 7.72, 5.33],
    ["Oils and Fats", "1.1.05", 4.21, 2.81],
    ["Fruits", "1.1.06", 2.88, 2.90],
    ["Vegetables", "1.1.07", 7.46, 4.41],
    ["Pulses and Products", "1.1.08", 2.95, 1.73],
    ["Sugar and Confectionery", "1.1.09", 1.70, 0.97],
    ["Spices", "1.1.10", 3.11, 1.79],
    ["Non-alcoholic Beverages", "1.2.11", 1.37, 1.13],
    ["Prepared Meals, Snacks, Sweets etc.", "1.1.12", 5.56, 5.54]
]

df = pd.DataFrame(
    weights,
    columns=[
        "subgroup",
        "subgroup_code",
        "rural_weight_pct",
        "urban_weight_pct"
    ]
)

df["base_year"] = 2012
df["geographic_scope"] = "All India"
df["weight_source"] = "NSS 68th Round Consumer Expenditure Survey"

output = (
    EXTERNAL_DATA_DIR
    / "all_india_cpi_2012_food_weights_benchmark.csv"
)

df.to_csv(output, index=False)

print("CPI BENCHMARK WEIGHTS SAVED")
print("=" * 65)

print(df.to_string(index=False))

print("\nRural food subgroup weight total:",
      round(df["rural_weight_pct"].sum(), 2))

print("Urban food subgroup weight total:",
      round(df["urban_weight_pct"].sum(), 2))

print("\nSaved:", output)
