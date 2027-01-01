
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler
from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

LOOKBACK = 12
SPLIT_DATE = "2023-10-01"

SECTORS = ["rural", "urban"]


def prepare_sector(sector):

    file_path = PROCESSED_DATA_DIR / f"{sector}_forecasting_data.csv"
    df = pd.read_csv(file_path, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")

    train = df[df.index < SPLIT_DATE]
    test = df[df.index >= SPLIT_DATE]

    scaler = MinMaxScaler()
    valid_train = train[["inflation"]].dropna()

    scaler.fit(valid_train)

    scaled_train = pd.Series(
        np.nan,
        index=train.index,
        dtype=float
    )

    scaled_train.loc[valid_train.index] = (
        scaler.transform(valid_train).flatten()
    )

    X_train, y_train = [], []

    for i in range(LOOKBACK, len(train)):

        window = scaled_train.iloc[i - LOOKBACK:i]
        target = scaled_train.iloc[i]

        if window.isna().any() or pd.isna(target):
            continue

        X_train.append(window.to_numpy())
        y_train.append(target)

    X_train = np.array(X_train).reshape(-1, LOOKBACK, 1)
    y_train = np.array(y_train)

    test_actual = test["inflation"].to_numpy()
    test_dates = test.index.strftime("%Y-%m-%d").to_numpy(dtype="U10")

    output_path = PROCESSED_DATA_DIR / f"{sector}_lstm_data.npz"

    np.savez(
        output_path,
        X_train=X_train,
        y_train=y_train,
        test_actual=test_actual,
        test_dates=test_dates
    )

    scaler_path = PROCESSED_DATA_DIR / f"{sector}_lstm_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    print(f"\n{sector.upper()} LSTM DATA")
    print("-" * 35)
    print("Training sequences:", len(X_train))
    print("Input shape:", X_train.shape)
    print("Training targets:", len(y_train))
    print("Test observations:", len(test_actual))
    print("Missing training values:", train["inflation"].isna().sum())
    print("Saved:", output_path)


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for sector in SECTORS:
        prepare_sector(sector)


if __name__ == "__main__":
    main()
