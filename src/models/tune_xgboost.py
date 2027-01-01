
import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.metrics import mean_absolute_error

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

SPLIT_DATE = pd.Timestamp("2023-10-01")

PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [2, 3],
    "learning_rate": [0.03, 0.05],
    "subsample": [0.8],
    "colsample_bytree": [0.8]
}

all_results = []

for sector in ["rural", "urban"]:

    df = pd.read_csv(
        PROCESSED_DATA_DIR / f"{sector}_xgboost_data.csv",
        parse_dates=["date"]
    )

    df = df.set_index("date")

    train = df.loc[df.index < SPLIT_DATE]

    X = train.drop(columns=["inflation"])
    y = train["inflation"]

    tscv = TimeSeriesSplit(n_splits=3)

    print(f"\n{sector.upper()} XGBOOST TUNING")
    print("-" * 50)

    for params in ParameterGrid(PARAM_GRID):

        fold_errors = []

        for train_idx, val_idx in tscv.split(X):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            model = xgb.XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
                **params
            )

            model.fit(X_train, y_train)

            predictions = model.predict(X_val)

            mae = mean_absolute_error(
                y_val,
                predictions
            )

            fold_errors.append(mae)

        result = {
            "sector": sector.title(),
            **params,
            "mean_cv_mae": np.mean(fold_errors),
            "std_cv_mae": np.std(fold_errors)
        }

        all_results.append(result)

        print(
            f"Parameters: {params} | "
            f"Mean CV MAE: {result['mean_cv_mae']:.4f}"
        )

results_df = pd.DataFrame(all_results)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    REPORTS_DIR / "xgboost_tuning_results.csv",
    index=False
)

print("\nBEST PARAMETERS BY SECTOR")
print("-" * 50)

for sector in ["Rural", "Urban"]:

    sector_results = results_df[
        results_df["sector"] == sector
    ]

    best = sector_results.loc[
        sector_results["mean_cv_mae"].idxmin()
    ]

    print(f"\n{sector}:")
    print(best.to_string())

print("\nXGBoost tuning completed.")
