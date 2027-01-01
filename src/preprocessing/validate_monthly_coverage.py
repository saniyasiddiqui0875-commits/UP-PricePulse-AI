import pandas as pd
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
)

# Expected 13 CPI subgroups per month
expected = 13

coverage = (
    df.groupby(["year", "month_num", "sector"])
    .size()
    .reset_index(name="observations")
)

coverage["status"] = coverage["observations"].apply(
    lambda x: "Complete" if x == expected else "Incomplete"
)

# Identify missing month-sector combinations
all_months = pd.MultiIndex.from_product(
    [range(2015, 2026), range(1, 13), ["Rural", "Urban"]],
    names=["year", "month_num", "sector"]
).to_frame(index=False)

coverage = all_months.merge(
    coverage,
    on=["year", "month_num", "sector"],
    how="left"
)

coverage["observations"] = coverage["observations"].fillna(0).astype(int)
coverage["status"] = coverage["status"].fillna("Missing")

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

coverage.to_csv(
    REPORTS_DIR / "monthly_coverage_report.csv",
    index=False
)

print("\nMONTHLY COVERAGE VALIDATION")
print("-" * 40)
print(coverage["status"].value_counts())
print("\nIncomplete or missing months:")
print(
    coverage[coverage["status"] != "Complete"].to_string(index=False)
)
print("\nReport saved:", REPORTS_DIR / "monthly_coverage_report.csv")