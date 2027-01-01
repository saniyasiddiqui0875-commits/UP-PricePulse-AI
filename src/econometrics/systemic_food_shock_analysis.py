
import pandas as pd
import numpy as np

from src.utils.paths import REPORTS_DIR

INPUT_FILE = REPORTS_DIR / "robust_food_shock_events.csv"

MONTHLY_OUTPUT = REPORTS_DIR / "monthly_systemic_food_shocks.csv"
EPISODES_OUTPUT = REPORTS_DIR / "systemic_food_shock_episodes.csv"
COINCIDENCE_OUTPUT = REPORTS_DIR / "rural_urban_shock_coincidence.csv"

SYSTEMIC_THRESHOLD = 3


def identify_systemic_episodes(monthly, sector):

    data = monthly[
        monthly["sector"] == sector
    ].sort_values("date").copy()

    data["is_systemic"] = (
        data["affected_subgroups"] >= SYSTEMIC_THRESHOLD
    )

    systemic = data[data["is_systemic"]].copy()

    if systemic.empty:
        return []

    month_number = (
        systemic["date"].dt.year * 12
        + systemic["date"].dt.month
    )

    systemic["episode_group"] = (
        month_number.diff().ne(1)
    ).cumsum()

    episodes = []

    for episode_id, group in systemic.groupby("episode_group"):

        episodes.append({
            "sector": sector,
            "start_date": group["date"].min(),
            "end_date": group["date"].max(),
            "duration_months": len(group),
            "total_shock_events": int(
                group["shock_events"].sum()
            ),
            "average_affected_subgroups": round(
                group["affected_subgroups"].mean(), 2
            ),
            "maximum_affected_subgroups": int(
                group["affected_subgroups"].max()
            )
        })

    return episodes


def main():

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    required = [
        "date",
        "subgroup",
        "sector",
        "modified_z_score",
        "shock_type"
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df = df.dropna(subset=required).copy()

    # Monthly shock breadth by sector
    monthly = (
        df.groupby(["date", "sector"])
        .agg(
            shock_events=("subgroup", "size"),
            affected_subgroups=("subgroup", "nunique"),
            positive_shocks=(
                "shock_type",
                lambda x: (x == "Positive inflation shock").sum()
            ),
            negative_shocks=(
                "shock_type",
                lambda x: (x == "Negative inflation shock").sum()
            )
        )
        .reset_index()
    )

    # Complete monthly calendar for both sectors
    calendar = pd.date_range(
        df["date"].min(),
        df["date"].max(),
        freq="MS"
    )

    full_index = pd.MultiIndex.from_product(
        [calendar, ["Rural", "Urban"]],
        names=["date", "sector"]
    )

    monthly = (
        monthly.set_index(["date", "sector"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    monthly["is_systemic"] = (
        monthly["affected_subgroups"]
        >= SYSTEMIC_THRESHOLD
    )

    monthly.to_csv(
        MONTHLY_OUTPUT,
        index=False
    )

    # Rural-urban monthly comparison
    wide = monthly.pivot(
        index="date",
        columns="sector",
        values="affected_subgroups"
    ).reset_index()

    wide["rural_systemic"] = (
        wide["Rural"] >= SYSTEMIC_THRESHOLD
    )

    wide["urban_systemic"] = (
        wide["Urban"] >= SYSTEMIC_THRESHOLD
    )

    wide["both_systemic"] = (
        wide["rural_systemic"]
        & wide["urban_systemic"]
    )

    wide["rural_only_systemic"] = (
        wide["rural_systemic"]
        & ~wide["urban_systemic"]
    )

    wide["urban_only_systemic"] = (
        wide["urban_systemic"]
        & ~wide["rural_systemic"]
    )

    wide.to_csv(
        COINCIDENCE_OUTPUT,
        index=False
    )

    # Episodes of widespread shocks
    episodes = []

    for sector in ["Rural", "Urban"]:

        episodes.extend(
            identify_systemic_episodes(
                monthly,
                sector
            )
        )

    episodes_df = pd.DataFrame(episodes)

    if not episodes_df.empty:
        episodes_df = episodes_df.sort_values(
            ["start_date", "sector"]
        )

    episodes_df.to_csv(
        EPISODES_OUTPUT,
        index=False
    )

    # Same subgroup shocked in both sectors in the same month
    rural = df[df["sector"] == "Rural"][
        ["date", "subgroup"]
    ]

    urban = df[df["sector"] == "Urban"][
        ["date", "subgroup"]
    ]

    common = rural.merge(
        urban,
        on=["date", "subgroup"],
        how="inner"
    )

    print("\nSYSTEMIC FOOD SHOCK ANALYSIS")
    print("=" * 85)

    print("Total individual shock events:", len(df))

    print(
        "Months with at least one shock:",
        df["date"].nunique()
    )

    print(
        "Rural systemic months:",
        int(
            monthly.loc[
                monthly["sector"] == "Rural",
                "is_systemic"
            ].sum()
        )
    )

    print(
        "Urban systemic months:",
        int(
            monthly.loc[
                monthly["sector"] == "Urban",
                "is_systemic"
            ].sum()
        )
    )

    print("\nSYSTEMIC EPISODES")
    print("-" * 85)

    if episodes_df.empty:
        print("No systemic episodes identified.")
    else:
        print(episodes_df.to_string(index=False))

    print("\nRURAL-URBAN SYSTEMIC COINCIDENCE")
    print("-" * 85)

    print(
        "Both sectors systemic:",
        int(wide["both_systemic"].sum())
    )

    print(
        "Rural only systemic:",
        int(wide["rural_only_systemic"].sum())
    )

    print(
        "Urban only systemic:",
        int(wide["urban_only_systemic"].sum())
    )

    print(
        "Same subgroup shocked in both sectors:",
        len(common)
    )

    print("\nSAVED FILES")
    print(MONTHLY_OUTPUT)
    print(EPISODES_OUTPUT)
    print(COINCIDENCE_OUTPUT)


if __name__ == "__main__":
    main()
