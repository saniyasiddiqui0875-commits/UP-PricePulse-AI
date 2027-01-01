import pandas as pd
from src.utils.paths import RAW_DATA_DIR

file_path = RAW_DATA_DIR / "up_food_cpi_2015_2025.csv"

df = pd.read_csv(file_path)

print("\nDATASET SHAPE:")
print(df.shape)

print("\nDATA TYPES:")
print(df.dtypes)

print("\nMISSING VALUES:")
print(df.isnull().sum())

print("\nDUPLICATE ROWS:")
print(df.duplicated().sum())

print("\nYEAR-WISE OBSERVATIONS:")
print(df.groupby(["year", "sector"]).size().unstack())

print("\nUNIQUE SUBGROUPS:")
print(df["subgroup"].nunique())

print("\nDATA SAMPLE:")
print(df.head())