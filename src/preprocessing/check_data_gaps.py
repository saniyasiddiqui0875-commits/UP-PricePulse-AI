import pandas as pd
from src.utils.paths import RAW_DATA_DIR

df = pd.read_csv(RAW_DATA_DIR / "up_food_cpi_2015_2025.csv")

month_order = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

print("\n2020 MONTH-WISE OBSERVATIONS")
result = (
    df[df["year"] == 2020]
    .groupby(["month", "sector"])
    .size()
    .unstack(fill_value=0)
    .reindex(month_order, fill_value=0)
)
print(result.to_string())

print("\n2020 MISSING MONTHS")
print(result[(result == 0).all(axis=1)].index.tolist())

print("\n2021 MISSING INFLATION BY MONTH")
missing = df[df["year"] == 2021].copy()
print(
    missing[missing["inflation"].isna()]
    .groupby(["month", "sector"])
    .size()
    .unstack(fill_value=0)
    .reindex(month_order, fill_value=0)
    .to_string()
)