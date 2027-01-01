import pandas as pd
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

# Load cleaned data
df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
)

df["date"] = pd.to_datetime(df["date"])

df = df.sort_values(
    ["sector", "subgroup", "date"]
)

# Overall inflation volatility
volatility = (
    df.groupby(["sector", "subgroup"])["inflation"]
    .agg(
        mean_inflation="mean",
        inflation_std="std",
        minimum="min",
        maximum="max"
    )
    .reset_index()
)

# Strict 12-calendar-month rolling volatility
rolling_results = []

for (sector, subgroup), group in df.groupby(
    ["sector", "subgroup"]
):
    series = group.set_index("date")["inflation"].sort_index()

    full_dates = pd.date_range(
        "2015-01-01", "2025-12-01", freq="MS"
    )

    series = series.reindex(full_dates)

    rolling_std = series.rolling(
        window=12,
        min_periods=12
    ).std()

    temp = rolling_std.rename(
        "rolling_12m_volatility"
    ).reset_index()

    temp.columns = ["date", "rolling_12m_volatility"]
    temp["sector"] = sector
    temp["subgroup"] = subgroup

    rolling_results.append(temp)

rolling_df = pd.concat(
    rolling_results,
    ignore_index=True
)

df = df.merge(
    rolling_df,
    on=["date", "sector", "subgroup"],
    how="left"
)

# Save reports
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

volatility.to_csv(
    REPORTS_DIR / "inflation_volatility_summary.csv",
    index=False
)

df.to_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_with_volatility.csv",
    index=False
)

print("\nVOLATILITY ANALYSIS COMPLETED")
print("-" * 40)
print("Overall volatility:")
print(volatility.round(3).to_string(index=False))

print("\nRolling volatility observations:",
      df["rolling_12m_volatility"].notna().sum())

print("\nSaved corrected dataset and summary.")