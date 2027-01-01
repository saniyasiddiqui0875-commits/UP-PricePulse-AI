
import pandas as pd

from src.utils.paths import REPORTS_DIR


EVENTS_FILE = REPORTS_DIR / "food_inflation_shock_events.csv"
TIMELINE_FILE = REPORTS_DIR / "monthly_food_shock_timeline.csv"

OUTPUT_FILE = REPORTS_DIR / "shock_episode_subgroup_summary.csv"
DETAIL_FILE = REPORTS_DIR / "shock_episode_event_details.csv"


def main():

    events = pd.read_csv(
        EVENTS_FILE,
        parse_dates=["date"]
    )

    timeline = pd.read_csv(
        TIMELINE_FILE,
        parse_dates=["month"]
    )

    # Reconstruct consecutive-month episode IDs
    timeline = timeline.sort_values("month").copy()

    timeline["active"] = timeline["total_shocks"] > 0

    timeline["new_episode"] = (
        timeline["active"]
        & ~timeline["active"].shift(1, fill_value=False)
    )

    timeline["episode_id"] = (
        timeline["new_episode"].cumsum()
    )

    active_timeline = timeline[
        timeline["active"]
    ][["month", "episode_id"]]

    # Attach episode IDs to individual shock events
    events["month"] = (
        events["date"].dt.to_period("M").dt.to_timestamp()
    )

    events = events.merge(
        active_timeline,
        on="month",
        how="inner"
    )

    # Episode-level subgroup and sector summary
    summary = (
        events.groupby(
            ["episode_id", "subgroup", "sector"]
        )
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
            average_inflation=("inflation", "mean"),
            average_z_score=("z_score", "mean"),
            maximum_absolute_z=(
                "z_score",
                lambda x: x.abs().max()
            )
        )
        .reset_index()
    )

    summary.to_csv(
        OUTPUT_FILE,
        index=False
    )

    events.to_csv(
        DETAIL_FILE,
        index=False
    )

    # Combined rural-urban subgroup ranking
    combined = (
        events.groupby(["episode_id", "subgroup"])
        .agg(
            total_shocks=("shock_type", "size"),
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

    print("\nSHOCK EPISODE SUBGROUP ANALYSIS")
    print("=" * 85)

    for episode_id in sorted(events["episode_id"].unique()):

        episode_events = events[
            events["episode_id"] == episode_id
        ]

        start = episode_events["month"].min()
        end = episode_events["month"].max()

        print(f"\nEPISODE {episode_id}: {start:%b %Y} to {end:%b %Y}")
        print("-" * 85)

        print("Total shock events:", len(episode_events))

        print("\nSubgroups contributing the most shocks:")

        episode_summary = combined[
            combined["episode_id"] == episode_id
        ].sort_values(
            "total_shocks",
            ascending=False
        )

        print(
            episode_summary.head(8).to_string(index=False)
        )

        print("\nSector distribution:")

        print(
            episode_events["sector"]
            .value_counts()
            .to_string()
        )

        print("\nShock direction:")

        print(
            episode_events["shock_type"]
            .value_counts()
            .to_string()
        )

    print("\nSAVED FILES")
    print(OUTPUT_FILE)
    print(DETAIL_FILE)


if __name__ == "__main__":
    main()
