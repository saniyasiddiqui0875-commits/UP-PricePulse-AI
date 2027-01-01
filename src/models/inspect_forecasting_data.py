import pandas as pd

from src.utils.paths import PROCESSED_DATA_DIR

file_path = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

df = pd.read_csv(file_path)

df["date"] = pd.to_datetime(df["date"])

print("\nFORECASTING DATA INSPECTION")
print("-" * 45)

print("\nDataset shape:", df.shape)

print("\nAvailable columns:")
print(df.columns.tolist())

print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())

print("\nObservations by sector:")
print(df.groupby("sector").size())

print("\nMissing inflation values:")
print(df.groupby("sector")["inflation"].apply(
    lambda x: x.isna().sum()
))

print("\nFood and Beverages-Overall:")
overall = df[
    df["subgroup"] == "Food and Beverages-Overall"
]

print(
    overall.groupby("sector")["inflation"]
    .agg(["count", "mean", "std", "min", "max"])
)

print("\nInspection completed.")