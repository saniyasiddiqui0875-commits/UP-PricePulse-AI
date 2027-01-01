
import asyncio
import json
import pandas as pd

from fastmcp import Client
from src.utils.paths import RAW_DATA_DIR

SERVER_URL = "https://mcp.mospi.gov.in/"

async def main():

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_records = []
    raw_responses = []

    async with Client(SERVER_URL) as client:

        for sector_code, sector_name in [
            ("1", "Rural"),
            ("2", "Urban")
        ]:

            print(f"\nDownloading {sector_name} CPI data...")

            page = 1
            limit = 100

            while True:

                filters = {
                    "base_year": "2012",
                    "series": "Current",
                    "year": "2015",
                    "state_code": "9",
                    "sector_code": sector_code,
                    "group_code": "1",
                    "limit": str(limit),
                    "page": str(page),
                    "Format": "JSON"
                }

                result = await client.call_tool(
                    "get_data",
                    {
                        "dataset": "CPI",
                        "filters": filters,
                        "user_query": (
                            f"Retrieve 2012-base CPI Food and "
                            f"Beverages data for Uttar Pradesh, "
                            f"{sector_name}, calendar year 2015."
                        )
                    }
                )

                if result.is_error:
                    raise RuntimeError(
                        f"API error for {sector_name}: "
                        f"{result.content}"
                    )

                payload = result.structured_content

                if payload is None:
                    for item in result.content:
                        text = getattr(item, "text", "")
                        if text:
                            try:
                                payload = json.loads(text)
                                break
                            except json.JSONDecodeError:
                                continue

                if not isinstance(payload, dict):
                    print("Unexpected response:", result.content)
                    break

                raw_responses.append({
                    "sector": sector_name,
                    "page": page,
                    "response": payload
                })

                records = payload.get("data", [])

                if isinstance(records, dict):
                    records = records.get("data", [])

                if not isinstance(records, list) or not records:
                    print(f"No more {sector_name} records.")
                    break

                all_records.extend(records)

                print(f"Page {page}: {len(records)} records")

                if len(records) < limit:
                    break

                page += 1

    if not all_records:
        print("\nNo observations retrieved.")
        print("Check the raw API response.")
        return

    df = pd.DataFrame(all_records)

    # Save original API responses
    json_path = RAW_DATA_DIR / "up_food_cpi_2015_raw.json"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            raw_responses,
            f,
            indent=4,
            ensure_ascii=False
        )

    # Save extracted observations
    csv_path = RAW_DATA_DIR / "up_food_cpi_2015.csv"
    df.to_csv(csv_path, index=False)

    print("\nDATA EXTRACTION COMPLETED")
    print("Total observations:", len(df))
    print("\nColumns:")
    print(df.columns.tolist())

    if "sector" in df.columns:
        print("\nSector-wise observations:")
        print(df["sector"].value_counts())

    print("\nFirst five observations:")
    print(df.head().to_string(index=False))

    print("\nSaved files:")
    print(csv_path)
    print(json_path)


if __name__ == "__main__":
    asyncio.run(main())
