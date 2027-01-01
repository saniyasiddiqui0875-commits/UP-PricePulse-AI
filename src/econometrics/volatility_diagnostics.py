import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.ar_model import AutoReg

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
)

df["date"] = pd.to_datetime(df["date"])

results = []

for sector in ["Rural", "Urban"]:

    data = df[
        (df["sector"] == sector) &
        (df["subgroup"] == "Food and Beverages-Overall")
    ][["date", "inflation"]].copy()

    data = data.set_index("date").sort_index()

    # Restore missing calendar months
    full_dates = pd.date_range(
        "2015-01-01", "2025-12-01", freq="MS"
    )

    series = data["inflation"].reindex(full_dates)

    # Identify continuous non-missing segments
    valid = series.notna()
    segment_id = (~valid).cumsum()

    segments = [
        segment.dropna()
        for _, segment in series[valid].groupby(segment_id[valid])
    ]

    continuous = max(segments, key=len)

    # ADF test on longest continuous segment
    adf_result = adfuller(
        continuous,
        autolag="AIC",
        regression="c"
    )

    # AR(1) mean equation
    ar_model = AutoReg(
        continuous,
        lags=1,
        trend="c"
    ).fit()

    residuals = ar_model.resid

    # ARCH-LM test on mean-equation residuals
    arch_result = het_arch(
        residuals,
        nlags=12
    )

    results.append({
        "sector": sector,
        "observations": len(continuous),
        "ADF_statistic": adf_result[0],
        "ADF_p_value": adf_result[1],
        "ARCH_LM_statistic": arch_result[0],
        "ARCH_LM_p_value": arch_result[1]
    })

results_df = pd.DataFrame(results)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    REPORTS_DIR / "volatility_diagnostics.csv",
    index=False
)

print("\nCORRECTED VOLATILITY DIAGNOSTICS")
print("-" * 45)
print(results_df.round(4).to_string(index=False))

print("\nSaved: reports/volatility_diagnostics.csv")