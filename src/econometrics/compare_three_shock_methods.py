
import pandas as pd
import numpy as np

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR

INPUT_FILE = PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"

OUTPUT_FILE = REPORTS_DIR / "three_method_shock_comparison.csv"
SUBGROUP_OUTPUT = REPORTS_DIR / "three_method_subgroup_comparison.csv"
PAIRWISE_OUTPUT = REPORTS_DIR / "three_method_pairwise_comparison.csv"

WINDOW = 36
MIN_OBSERVATIONS = 24

STATIC_THRESHOLD = 2.0
ROLLING_THRESHOLD = 2.0
ROBUST_THRESHOLD = 3.5


def calculate_mad(values):
    median = np.median(values)
    return np.median(np.abs(values - median))


def analyse_series(group):

    group = group.sort_values("date").set_index("date")

    calendar = pd.date_range(
        group.index.min(),
        group.index.max(),
        freq="MS"
    )

    series = group["inflation"].reindex(calendar)

    # 1. Full-sample Z-score
    static_mean = series.mean()
    static_std = series.std()

    if pd.notna(static_std) and static_std > 0:
        static_z = (series - static_mean) / static_std
    else:
        static_z = pd.Series(np.nan, index=calendar)

    # 2. Rolling standard Z-score
    rolling_mean = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .mean()
        .shift(1)
    )

    rolling_std = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .std()
        .shift(1)
    )

    rolling_z = (
        (series - rolling_mean) / rolling_std
    )

    # 3. Robust rolling modified Z-score
    rolling_median = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .median()
        .shift(1)
    )

    rolling_mad = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .apply(calculate_mad, raw=True)
        .shift(1)
    )

    rolling_iqr = (
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .quantile(0.75)
        -
        series.rolling(
            WINDOW,
            min_periods=MIN_OBSERVATIONS
        )
        .quantile(0.25)
    ).shift(1)

    mad_scale = 1.4826 * rolling_mad
    iqr_scale = rolling_iqr / 1.349

    robust_scale = mad_scale.where(
        mad_scale > 0,
        iqr_scale
    )

    robust_scale = robust_scale.where(
        robust_scale > 0
    )

    robust_z = (
        (series - rolling_median) / robust_scale
    )

    # Remove infinite values
    static_z = static_z.replace(
        [np.inf, -np.inf], np.nan
    )

    rolling_z = rolling_z.replace(
        [np.inf, -np.inf], np.nan
    )

    robust_z = robust_z.replace(
        [np.inf, -np.inf], np.nan
    )

    result = pd.DataFrame({
        "date": calendar,
        "inflation": series.values,
        "static_z": static_z.values,
        "rolling_z": rolling_z.values,
        "robust_z": robust_z.values
    })

    result["static_shock"] = (
        result["static_z"].abs() >= STATIC_THRESHOLD
    )

    result["rolling_shock"] = (
        result["rolling_z"].abs() >= ROLLING_THRESHOLD
    )

    result["robust_shock"] = (
        result["robust_z"].abs() >= ROBUST_THRESHOLD
    )

    result["static_direction"] = np.select(
        [
            result["static_z"] >= STATIC_THRESHOLD,
            result["static_z"] <= -STATIC_THRESHOLD
        ],
        ["Positive", "Negative"],
        default="Normal"
    )

    result["rolling_direction"] = np.select(
        [
            result["rolling_z"] >= ROLLING_THRESHOLD,
            result["rolling_z"] <= -ROLLING_THRESHOLD
        ],
        ["Positive", "Negative"],
        default="Normal"
    )

    result["robust_direction"] = np.select(
        [
            result["robust_z"] >= ROBUST_THRESHOLD,
            result["robust_z"] <= -ROBUST_THRESHOLD
        ],
        ["Positive", "Negative"],
        default="Normal"
    )

    return result.reset_index(drop=True)


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df = df[
        (df["subgroup"] != "Food and Beverages-Overall")
        & df["inflation"].notna()
    ].copy()

    results = []

    for (subgroup, sector), group in df.groupby(
        ["subgroup", "sector"]
    ):

        result = analyse_series(group)

        result["subgroup"] = subgroup
        result["sector"] = sector

        results.append(result)

    output = pd.concat(
        results,
        ignore_index=True
    )

    # Identical evaluation support for all three methods
    common = output[
        output["inflation"].notna()
        & np.isfinite(output["static_z"])
        & np.isfinite(output["rolling_z"])
        & np.isfinite(output["robust_z"])
    ].copy()

    # Eight possible classification combinations
    conditions = [
        common["static_shock"]
        & common["rolling_shock"]
        & common["robust_shock"],

        common["static_shock"]
        & common["rolling_shock"]
        & ~common["robust_shock"],

        common["static_shock"]
        & ~common["rolling_shock"]
        & common["robust_shock"],

        ~common["static_shock"]
        & common["rolling_shock"]
        & common["robust_shock"],

        common["static_shock"]
        & ~common["rolling_shock"]
        & ~common["robust_shock"],

        ~common["static_shock"]
        & common["rolling_shock"]
        & ~common["robust_shock"],

        ~common["static_shock"]
        & ~common["rolling_shock"]
        & common["robust_shock"]
    ]

    labels = [
        "All three methods",
        "Static and rolling only",
        "Static and robust only",
        "Rolling and robust only",
        "Static only",
        "Rolling only",
        "Robust only"
    ]

    common["classification"] = np.select(
        conditions,
        labels,
        default="Neither method"
    )

    common.to_csv(
        OUTPUT_FILE,
        index=False
    )

    # Subgroup comparison
    subgroup_summary = (
        common.groupby("subgroup")
        .agg(
            observations=("inflation", "count"),
            static_shocks=("static_shock", "sum"),
            rolling_shocks=("rolling_shock", "sum"),
            robust_shocks=("robust_shock", "sum"),
            all_three=("classification",
                       lambda x: (x == "All three methods").sum()),
            neither=("classification",
                     lambda x: (x == "Neither method").sum())
        )
        .reset_index()
    )

    subgroup_summary.to_csv(
        SUBGROUP_OUTPUT,
        index=False
    )

    # Pairwise agreement
    pairs = [
        ("Static", "static_shock", "Rolling", "rolling_shock"),
        ("Static", "static_shock", "Robust", "robust_shock"),
        ("Rolling", "rolling_shock", "Robust", "robust_shock")
    ]

    pairwise_rows = []

    for name1, col1, name2, col2 in pairs:

        a = common[col1]
        b = common[col2]

        pairwise_rows.append({
            "method_1": name1,
            "method_2": name2,
            "both_detected": int((a & b).sum()),
            "method_1_only": int((a & ~b).sum()),
            "method_2_only": int((~a & b).sum()),
            "neither": int((~a & ~b).sum()),
            "agreement_pct": round((a == b).mean() * 100, 2)
        })

    pairwise = pd.DataFrame(pairwise_rows)

    pairwise.to_csv(
        PAIRWISE_OUTPUT,
        index=False
    )

    print("\nTHREE-METHOD SHOCK DETECTION COMPARISON")
    print("=" * 85)

    print("Common observations:", len(common))

    print("\nTOTAL SHOCKS BY METHOD")
    print("-" * 85)

    print("Full-sample Z-score:", int(common["static_shock"].sum()))
    print("Rolling Z-score:", int(common["rolling_shock"].sum()))
    print("Robust modified Z-score:", int(common["robust_shock"].sum()))

    print("\nTHREE-METHOD CLASSIFICATION")
    print("-" * 85)

    print(
        common["classification"]
        .value_counts()
        .to_string()
    )

    print("\nPAIRWISE COMPARISON")
    print("-" * 85)

    print(pairwise.to_string(index=False))

    print("\nSUBGROUP COMPARISON")
    print("-" * 85)

    print(
        subgroup_summary.sort_values(
            "robust_shocks",
            ascending=False
        ).to_string(index=False)
    )

    print("\nVALIDATION")
    print("-" * 85)

    print(
        "Classification total:",
        common["classification"].value_counts().sum()
    )

    print(
        "All three detected:",
        int(
            (
                common["static_shock"]
                & common["rolling_shock"]
                & common["robust_shock"]
            ).sum()
        )
    )

    print("\nSAVED FILES")
    print(OUTPUT_FILE)
    print(SUBGROUP_OUTPUT)
    print(PAIRWISE_OUTPUT)


if __name__ == "__main__":
    main()
