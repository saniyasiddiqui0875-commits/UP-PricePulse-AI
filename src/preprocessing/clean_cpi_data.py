import pandas as pd
from src.utils.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR

# Load original raw data
input_file = RAW_DATA_DIR / "up_food_cpi_2015_2025.csv"
df = pd.read_csv(input_file)

# Standardise column names
df.columns = df.columns.str.strip().str.lower()

# Convert month names into month numbers
month_map = {
    "January": 1, "February": 2, "March": 3,
    "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9,
    "October": 10, "November": 11, "December": 12
}

df["month_num"] = df["month"].map(month_map)

# Create monthly date variable
df["date"] = pd.to_datetime(
    dict(year=df["year"], month=df["month_num"], day=1)
)

# Convert numeric columns
for column in ["year", "month_num", "index", "inflation"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

# Remove exact duplicate records, if any
df = df.drop_duplicates()

# Sort observations chronologically
df = df.sort_values(
    ["sector", "subgroup", "date"]
).reset_index(drop=True)

# Save cleaned dataset
output_file = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
df.to_csv(output_file, index=False)

# Display summary
print("\nCLEANING COMPLETED")
print("-" * 40)
print("Dataset shape:", df.shape)
print("Duplicate rows:", df.duplicated().sum())
print("\nMissing values:")
print(df.isnull().sum())
print("\nSector distribution:")
print(df["sector"].value_counts())
print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())
print("\nSaved to:", output_file)