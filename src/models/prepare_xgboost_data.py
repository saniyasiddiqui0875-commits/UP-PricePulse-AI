
import pandas as pd

from src.utils.paths import PROCESSED_DATA_DIR

LAGS = [1, 2, 3, 6, 12]
WINDOWS = [3, 6, 12]

for sector in ["rural", "urban"]:

    file_path = (
        PROCESSED_DATA_DIR /
        f"{sector}_forecasting_data.csv"
    )

    df = pd.read_csv(file_path, parse_dates=["date"])
    df = df.set_index("date").asfreq("MS")

    data = pd.DataFrame(index=df.index)
    data["inflation"] = df["inflation"]

    # Historical lag features
    for lag in LAGS:
        data[f"lag_{lag}"] = data["inflation"].shift(lag)

    # Historical rolling features
    for window in WINDOWS:
        shifted = data["inflation"].shift(1)

        data[f"rolling_mean_{window}"] = (
            shifted.rolling(window=window).mean()
        )

        data[f"rolling_std_{window}"] = (
            shifted.rolling(window=window).std()
        )

    # Calendar features
    data["month"] = data.index.month
    data["quarter"] = data.index.quarter

    # Remove rows without sufficient historical information
    data = data.dropna()

    output_path = (
        PROCESSED_DATA_DIR /
        f"{sector}_xgboost_data.csv"
    )

    data.to_csv(output_path, index_label="date")

    print(f"\n{sector.upper()} XGBOOST DATA")
    print("-" * 40)
    print("Observations:", len(data))
    print("Features:", len(data.columns) - 1)
    print("Date range:", data.index.min(), "to", data.index.max())
    print("Missing values:", data.isna().sum().sum())
    print("Saved:", output_path)

print("\nXGBoost feature preparation completed.")
