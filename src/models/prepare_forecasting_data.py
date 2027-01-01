import pandas as pd

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)

df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
)

df["date"] = pd.to_datetime(df["date"])

df = df[
    df["subgroup"] == "Food and Beverages-Overall"
].copy()

df = df.sort_values(["sector", "date"])

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

for sector in ["Rural", "Urban"]:

    data = df[df["sector"] == sector][
        ["date", "inflation"]
    ].copy()

    data = data.set_index("date").asfreq("MS")

    # Preserve missing observations
    data["inflation"] = pd.to_numeric(
        data["inflation"],
        errors="coerce"
    )

    # Chronological split: first 80% of calendar months
    split_date = data.index[
        int(len(data) * 0.8)
    ]

    train = data.loc[data.index < split_date]
    test = data.loc[data.index >= split_date]

    print(f"\n{sector.upper()} FORECASTING DATA")
    print("-" * 40)
    print("Training period:", train.index.min(), "to", train.index.max())
    print("Testing period:", test.index.min(), "to", test.index.max())
    print("Training observations:", train["inflation"].notna().sum())
    print("Testing observations:", test["inflation"].notna().sum())
    print("Missing training values:", train["inflation"].isna().sum())
    print("Missing testing values:", test["inflation"].isna().sum())

    data.to_csv(
        PROCESSED_DATA_DIR /
        f"{sector.lower()}_forecasting_data.csv"
    )

print("\nForecasting datasets prepared.")