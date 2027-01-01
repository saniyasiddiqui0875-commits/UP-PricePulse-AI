import pandas as pd
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
)

# Descriptive statistics for CPI index
index_stats = (
    df.groupby(["sector", "subgroup"])["index"]
    .agg(["count", "mean", "std", "min", "max"])
    .reset_index()
)

# Descriptive statistics for inflation
inflation_stats = (
    df.groupby(["sector", "subgroup"])["inflation"]
    .agg(["count", "mean", "std", "min", "max"])
    .reset_index()
)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

index_stats.to_csv(
    REPORTS_DIR / "cpi_descriptive_statistics.csv",
    index=False
)

inflation_stats.to_csv(
    REPORTS_DIR / "inflation_descriptive_statistics.csv",
    index=False
)

print("\nDESCRIPTIVE STATISTICS GENERATED")
print("-" * 40)

print("\nCPI INDEX STATISTICS")
print(index_stats.round(3).to_string(index=False))

print("\nINFLATION STATISTICS")
print(inflation_stats.round(3).to_string(index=False))

print("\nReports saved in:", REPORTS_DIR)