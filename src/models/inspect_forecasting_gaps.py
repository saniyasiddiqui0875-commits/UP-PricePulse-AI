import pandas as pd

from src.utils.paths import PROCESSED_DATA_DIR

for sector in ["rural", "urban"]:

    file_path = (
        PROCESSED_DATA_DIR /
        f"{sector}_forecasting_data.csv"
    )

    df = pd.read_csv(file_path, parse_dates=["date"])

    missing = df[df["inflation"].isna()]

    print(f"\n{sector.upper()} MISSING MONTHS")
    print("-" * 35)

    if missing.empty:
        print("No missing values.")
    else:
        print(missing["date"].dt.strftime("%B %Y").to_string(index=False))

print("\nGap inspection completed.")