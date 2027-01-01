
import pandas as pd
import numpy as np

from src.utils.paths import PROCESSED_DATA_DIR, REPORTS_DIR


INPUT_FILE = REPORTS_DIR / "food_inflation_shock_events.csv"

MONTHLY_OUTPUT = REPORTS_DIR / "monthly_food_shock_timeline.csv"
COINCIDENCE_OUTPUT = REPORTS_DIR / "rural_urban_shock_coincidence.csv"
EPISODE_OUTPUT = REPORTS_DIR / "food_inflation_shock_episodes.csv"


def main():

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    df["month"] = df["date"].dt.to_period("M").dt.to_timestamp()

    # --------------------------------------------------
    # 1. Monthly shock timeline
    # --------------------------------------------------

    monthly = (
        df.groupby(["month", "sector"])
        .agg(
            total_shocks=("shock_type", "size"),
            positive_shocks=(
                "shock_type",
                lambda x: (x == "Positive inflation shock").sum()
            ),
            negative_shocks=(
                "shock_type",
                lambda x: (x == "Negative inflation shock").sum()
            ),
            affected_subgroups=(
                "subgroup", "nunique"
            )
        )
        .reset_index()
    )

    calendar = pd.date_range(
        start=df["month"].min(),
        end=df["month"].max(),
        freq="MS"
    )

    sectors = ["Rural", "Urban"]

    complete_index = pd.MultiIndex.from_product(
        [calendar, sectors],
        names=["month", "sector"]
    )

    monthly = (
        monthly.set_index(["month", "sector"])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )

    monthly_wide = monthly.pivot(
        index="month",
        columns="sector",
        values="total_shocks"
    ).fillna(0)

    monthly_wide = monthly_wide.rename(
        columns={
            "Rural": "rural_shocks",
            "Urban": "urban_shocks"
        }
    )

    monthly_wide["total_shocks"] = (
        monthly_wide["rural_shocks"]
        + monthly_wide["urban_shocks"]
    )

    monthly_wide["both_sectors"] = (
        (monthly_wide["rural_shocks"] > 0)
        & (monthly_wide["urban_shocks"] > 0)
    )

    monthly_wide["any_shock"] = (
        monthly_wide["total_shocks"] > 0
    )

    monthly_wide.reset_index().to_csv(
        MONTHLY_OUTPUT,
        index=False
    )

    # --------------------------------------------------
    # 2. Rural-urban coincidence by subgroup and month
    # --------------------------------------------------

    coincidence = (
        df.groupby(["date", "subgroup", "sector"])
        .size()
        .unstack("sector", fill_value=0)
        .reset_index()
    )

    for sector in sectors:
        if sector not in coincidence.columns:
            coincidence[sector] = 0

    coincidence["rural_shock"] = (
        coincidence["Rural"] > 0
    )

    coincidence["urban_shock"] = (
        coincidence["Urban"] > 0
    )

    coincidence["coincidence"] = np.select(
        [
            coincidence["rural_shock"]
            & coincidence["urban_shock"],

            coincidence["rural_shock"],

            coincidence["urban_shock"]
        ],
        [
            "Both sectors",
            "Rural only",
            "Urban only"
        ],
        default="Neither"
    )

    coincidence.to_csv(
        COINCIDENCE_OUTPUT,
        index=False
    )

    # --------------------------------------------------
    # 3. Consecutive-month shock episodes
    # --------------------------------------------------

    timeline = monthly_wide.reset_index().copy()

    timeline["active"] = (
        timeline["total_shocks"] > 0
    )

    timeline["new_episode"] = (
        timeline["active"]
        & ~timeline["active"].shift(1, fill_value=False)
    )

    timeline["episode_id"] = (
        timeline["new_episode"].cumsum()
    )

    active_months = timeline[
        timeline["active"]
    ].copy()

    episodes = (
        active_months.groupby("episode_id")
        .agg(
            start_month=("month", "min"),
            end_month=("month", "max"),
            duration_months=("month", "size"),
            total_shocks=("total_shocks", "sum"),
            rural_shocks=("rural_shocks", "sum"),
            urban_shocks=("urban_shocks", "sum"),
            months_with_both_sectors=(
                "both_sectors", "sum"
            )
        )
        .reset_index()
    )

    if not episodes.empty:
        episodes["episode_type"] = np.select(
            [
                (episodes["rural_shocks"] > 0)
                & (episodes["urban_shocks"] > 0),

                episodes["rural_shocks"] > 0,

                episodes["urban_shocks"] > 0
            ],
            [
                "Rural and Urban",
                "Rural only",
                "Urban only"
            ],
            default="Unknown"
        )

    episodes.to_csv(
        EPISODE_OUTPUT,
        index=False
    )

    # --------------------------------------------------
    # 4. Print results
    # --------------------------------------------------

    print("\nHISTORICAL FOOD INFLATION SHOCK EPISODES")
    print("=" * 85)

    print("Total detected shock events:", len(df))
    print("Months covered:", len(calendar))
    print("Months with at least one shock:", int(timeline["active"].sum()))
    print("Total consecutive-month episodes:", len(episodes))

    print("\nMONTHS WITH THE MOST SHOCKS")
    print("-" * 85)

    print(
        timeline.sort_values(
            "total_shocks", ascending=False
        )[
            [
                "month",
                "rural_shocks",
                "urban_shocks",
                "total_shocks",
                "both_sectors"
            ]
        ].head(15).to_string(index=False)
    )

    print("\nSHOCK EPISODE SUMMARY")
    print("-" * 85)

    if not episodes.empty:
        print(
            episodes.sort_values(
                "total_shocks", ascending=False
            ).to_string(index=False)
        )
    else:
        print("No shock episodes detected.")

    print("\nRURAL-URBAN COINCIDENCE")
    print("-" * 85)

    print(
        coincidence["coincidence"]
        .value_counts()
        .to_string()
    )

    print("\nSAVED FILES")
    print(MONTHLY_OUTPUT)
    print(COINCIDENCE_OUTPUT)
    print(EPISODE_OUTPUT)


if __name__ == "__main__":
    main()
