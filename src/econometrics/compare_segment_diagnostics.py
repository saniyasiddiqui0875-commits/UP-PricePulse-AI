import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.stats.diagnostic import het_arch

from src.utils.paths import (
    PROCESSED_DATA_DIR,
    REPORTS_DIR
)

df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
)

df["date"] = pd.to_datetime(df["date"])

full_dates = pd.date_range(
    "2015-01-01", "2025-12-01", freq="MS"
)

results = []

for sector in ["Rural", "Urban"]:

    data = df[
        (df["sector"] == sector) &
        (df["subgroup"] == "Food and Beverages-Overall")
    ].set_index("date")["inflation"]

    series = data.reindex(full_dates)

    segment_id = series.isna().cumsum()

    segments = [
        segment.dropna()
        for _, segment in series[series.notna()].groupby(
            segment_id[series.notna()]
        )
    ]

    for i, segment in enumerate(segments, 1):

        if len(segment) < 50:
            continue

        adf_stat, adf_p, *_ = adfuller(
            segment,
            regression="c",
            autolag="AIC"
        )

        model = AutoReg(
            segment,
            lags=1,
            trend="c",
        ).fit()

        arch_stat, arch_p, *_ = het_arch(
            model.resid,
            nlags=12
        )

        results.append({
            "sector": sector,
            "segment": i,
            "start": segment.index.min(),
            "end": segment.index.max(),
            "observations": len(segment),
            "ADF_statistic": adf_stat,
            "ADF_p_value": adf_p,
            "ARCH_LM_statistic": arch_stat,
            "ARCH_LM_p_value": arch_p
        })

result_df = pd.DataFrame(results)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

result_df.to_csv(
    REPORTS_DIR / "segment_diagnostics_comparison.csv",
    index=False
)

print("\nSEGMENT DIAGNOSTICS COMPARISON")
print("-" * 65)
print(result_df.round(4).to_string(index=False))

print("\nSaved: reports/segment_diagnostics_comparison.csv")