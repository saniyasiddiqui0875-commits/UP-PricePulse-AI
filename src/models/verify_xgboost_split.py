import pandas as pd

from src.utils.paths import PROCESSED_DATA_DIR

split_date = pd.Timestamp("2023-10-01")

for sector in ["rural", "urban"]:

    df = pd.read_csv(
        PROCESSED_DATA_DIR / f"{sector}_xgboost_data.csv",
        parse_dates=["date"]
    )

    train = df[df["date"] < split_date]
    test = df[df["date"] >= split_date]

    print(f"\n{sector.upper()}")
    print("-" * 35)
    print("Training observations:", len(train))
    print("Testing observations:", len(test))
    print("Test start:", test["date"].min())
    print("Test end:", test["date"].max())