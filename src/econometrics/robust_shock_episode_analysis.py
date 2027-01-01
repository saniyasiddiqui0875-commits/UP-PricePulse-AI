
import pandas as pd
import numpy as np

from src.utils.paths import REPORTS_DIR

INPUT_FILE = REPORTS_DIR / "robust_food_shock_events.csv"

EPISODES_OUTPUT = REPORTS_DIR / "robust_shock_episodes.csv"
SUMMARY_OUTPUT = REPORTS_DIR / "robust_shock_episode_summary.csv"
DETAILS_OUTPUT = REPORTS_DIR / "robust_shock_episode_details.csv"


def identify_episodes(group):

    group = group.sort_values("date").copy()

    # Consecutive calendar months belong to the same episode
    month_number = (
        group["date"].dt.year * 12
        + group["date"].dt.month
    )

    group["month_gap"] = month_number.diff()

    group["episode_group"] = (
        group["month_gap"].ne(1)
    ).cumsum()

    episodes = []

    for episode_number, episode in group.groupby(
        "episode_group"
    ):

        dates = episode["date"]

        direction = (
            "Positive"
            if (episode["modified_z_score"] > 0).all()
            else "Negative"
            if (episode["modified_z_score"] < 0).all()
            else "Mixed"
        )

        episodes.append({
            "subgroup": episode["subgroup"].iloc[0],
            "sector": episode["sector"].iloc[0],
            "episode_start": dates.min(),
            "episode_end": dates.max(),
            "duration_months": len(episode),
            "direction": direction,
            "event_count": len(episode),
            "average_inflation": episode["inflation"].mean(),
            "average_modified_z": episode["modified_z_score"].mean(),
            "maximum_absolute_modified_z": (
                episode["modified_z_score"].abs().max()
            ),
            "positive_events": (
                episode["modified_z_score"] > 0
            ).sum(),
            "negative_events": (
                episode["modified_z_score"] < 0
            ).sum()
        })

    return episodes


def main():

    df = pd.read_csv(
        INPUT_FILE,
        parse_dates=["date"]
    )

    required_columns = [
        "date",
        "subgroup",
        "sector",
        "inflation",
        "modified_z_score"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df.dropna(
        subset=required_columns
    ).copy()

    df = df.sort_values(
        ["subgroup", "sector", "date"]
    )

    all_episodes = []

    for (subgroup, sector), group in df.groupby(
        ["subgroup", "sector"]
    ):

        episodes = identify_episodes(group)

        all_episodes.extend(episodes)

    episodes_df = pd.DataFrame(all_episodes)

    if episodes_df.empty:
        print("No shock episodes found.")
        return

    episodes_df = episodes_df.sort_values(
        ["episode_start", "subgroup", "sector"]
    ).reset_index(drop=True)

    episodes_df.insert(
        0,
        "episode_id",
        range(1, len(episodes_df) + 1)
    )

    episodes_df.to_csv(
        EPISODES_OUTPUT,
        index=False
    )

    # Overall subgroup and sector summary
    summary = (
        episodes_df.groupby(["subgroup", "sector"])
        .agg(
            episode_count=("episode_id", "count"),
            total_shock_months=("event_count", "sum"),
            average_duration=("duration_months", "mean"),
            maximum_duration=("duration_months", "max"),
            average_shock_magnitude=(
                "maximum_absolute_modified_z",
                "mean"
            )
        )
        .reset_index()
    )

    summary.to_csv(
        SUMMARY_OUTPUT,
        index=False
    )

    # Individual event details
    details = df.merge(
        episodes_df[
            [
                "episode_id",
                "subgroup",
                "sector",
                "episode_start",
                "episode_end"
            ]
        ],
        on=["subgroup", "sector"],
        how="left"
    )

    details = details[
        (details["date"] >= details["episode_start"])
        & (details["date"] <= details["episode_end"])
    ].copy()

    details.to_csv(
        DETAILS_OUTPUT,
        index=False
    )

    print("\nROBUST FOOD SHOCK EPISODE ANALYSIS")
    print("=" * 85)

    print("Total shock events:", len(df))
    print("Total episodes:", len(episodes_df))

    print(
        "Total shock months:",
        episodes_df["event_count"].sum()
    )

    print(
        "Average episode duration:",
        round(episodes_df["duration_months"].mean(), 2)
    )

    print(
        "Longest episode:",
        episodes_df["duration_months"].max(),
        "months"
    )

    print("\nEPISODE DIRECTION")
    print("-" * 85)

    print(
        episodes_df["direction"]
        .value_counts()
        .to_string()
    )

    print("\nSECTOR SUMMARY")
    print("-" * 85)

    print(
        episodes_df.groupby("sector")
        .agg(
            episodes=("episode_id", "count"),
            shock_months=("event_count", "sum"),
            average_duration=("duration_months", "mean"),
            maximum_duration=("duration_months", "max")
        )
        .round(2)
        .to_string()
    )

    print("\nLONGEST EPISODES")
    print("-" * 85)

    print(
        episodes_df.sort_values(
            "duration_months",
            ascending=False
        )[
            [
                "episode_id",
                "subgroup",
                "sector",
                "episode_start",
                "episode_end",
                "duration_months",
                "direction",
                "average_modified_z",
                "maximum_absolute_modified_z"
            ]
        ].head(15).to_string(index=False)
    )

    print("\nSAVED FILES")
    print(EPISODES_OUTPUT)
    print(SUMMARY_OUTPUT)
    print(DETAILS_OUTPUT)


if __name__ == "__main__":
    main()
