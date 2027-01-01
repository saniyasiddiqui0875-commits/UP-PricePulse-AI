import pandas as pd
from src.utils.paths import RAW_DATA_DIR

df = pd.read_csv(RAW_DATA_DIR / "up_food_cpi_2015_2025.csv")

month_map = {
    "January": 1, "February": 2, "March": 3,
    "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9,
    "October": 10, "November": 11, "December": 12
}

df["month_num"] = df["month"].map(month_map)

df["date"] = pd.to_datetime(
    dict(year=df["year"], month=df["month_num"], day=1)
)

# Match each observation with the same calendar month
# in the previous year.
previous = df[["sector", "subgroup", "date", "index"]].copy()

previous["date"] = (
    previous["date"] + pd.DateOffset(years=1)
)

previous = previous.rename(
    columns={"index": "previous_year_index"}
)

df = df.merge(
    previous,
    on=["sector", "subgroup", "date"],
    how="left"
)

df["calculated_inflation"] = (
    (df["index"] / df["previous_year_index"] - 1) * 100
)

df["difference"] = (
    df["inflation"] - df["calculated_inflation"]
).abs()

valid = df.dropna(
    subset=["inflation", "calculated_inflation"]
)

print("\nCORRECTED VALIDATION SUMMARY")
print("Comparable observations:", len(valid))
print("Mean absolute difference:", valid["difference"].mean())
print("Maximum absolute difference:", valid["difference"].max())

print("\nLARGEST 10 DIFFERENCES")
print(
    valid.nlargest(10, "difference")[
        ["year", "month", "sector", "subgroup",
         "inflation", "calculated_inflation", "difference"]
    ].to_string(index=False)
)