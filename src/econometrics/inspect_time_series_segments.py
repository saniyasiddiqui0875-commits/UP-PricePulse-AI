import pandas as pd
from src.utils.paths import PROCESSED_DATA_DIR

df = pd.read_csv(
    PROCESSED_DATA_DIR / "up_food_cpi_cleaned.csv"
)

df["date"] = pd.to_datetime(df["date"])

full_dates = pd.date_range(
    "2015-01-01", "2025-12-01", freq="MS"
)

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

    print(f"\n{sector.upper()} DATA SEGMENTS")
    print("-" * 40)

    for i, segment in enumerate(segments, 1):
        print(
            f"Segment {i}: "
            f"{segment.index.min().strftime('%b %Y')} to "
            f"{segment.index.max().strftime('%b %Y')} | "
            f"{len(segment)} observations"
        )