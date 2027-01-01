
import asyncio
import json
import pandas as pd

from fastmcp import Client
from src.utils.paths import RAW_DATA_DIR

SERVER_URL = "https://mcp.mospi.gov.in/"

YEARS = range(2015, 2026)

SECTORS = {
    "1": "Rural",
    "2": "Urban"
}

LIMIT = 100
MAX_PAGES = 30


async def fetch_sector_data(client, year, sector_code, sector_name):

    records = []
    page = 1

    while page <= MAX_PAGES:

        filters = {
            "base_year": "2012",
            "series": "Current",
            "year": str(year),
            "state_code": "9",
            "sector_code": sector_code,
            "group_code": "1",
            "limit": str(LIMIT),
            "page": str(page),
            "Format": "JSON"
        }

        result = await client.call_tool(
            "get_data",
            {
                "dataset": "CPI",
                "filters": filters,
                "user_query": (
                    f"Retrieve 2012-base monthly Food and "
                    f"Beverages CPI for Uttar Pradesh, "
                    f"{sector_name}, year {year}."
                )
            }
        )

        if result.is_error:
            raise RuntimeError(
                f"API error: {year}, {sector_name}, page {page}"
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
            raise ValueError("Unexpected API response.")

        page_records = payload.get("data", [])

        if isinstance(page_records, dict):
            page_records = page_records.get("data", [])

        if not isinstance(page_records, list) or not page_records:
            break

        records.extend(page_records)

        if len(page_records) < LIMIT:
            break

        page += 1

    if page > MAX_PAGES:
        raise RuntimeError(
            f"Maximum page limit reached for {year}, {sector_name}"
        )

    print(f"{year} | {sector_name}: {len(records)} records")

    return records


async def main():

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    all_records = []
    extraction_log = []

    print("UP PRICEPULSE AI")
    print("Full CPI data extraction: 2015–2025")
    print("-" * 45)

    async with Client(SERVER_URL) as client:

        for year in YEARS:

            for sector_code, sector_name in SECTORS.items():

                records = await fetch_sector_data(
                    client,
                    year,
                    sector_code,
                    sector_name
                )

                all_records.extend(records)

                extraction_log.append({
                    "year": year,
                    "sector": sector_name,
                    "records": len(records)
                })

    if not all_records:
        print("No CPI observations retrieved.")
        return

    df = pd.DataFrame(all_records)

    # Save original observations
    json_path = RAW_DATA_DIR / "up_food_cpi_2015_2025_raw.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(all_records, file, indent=4, ensure_ascii=False)

    # Save extracted observations
    csv_path = RAW_DATA_DIR / "up_food_cpi_2015_2025.csv"
    df.to_csv(csv_path, index=False)

    # Save extraction log
    log_path = RAW_DATA_DIR / "cpi_extraction_log.csv"
    pd.DataFrame(extraction_log).to_csv(log_path, index=False)

    print("\nEXTRACTION COMPLETED")
    print("-" * 45)
    print("Total observations:", len(df))

    print("\nObservations by year and sector:")
    print(
        df.groupby(["year", "sector"])
        .size()
        .unstack(fill_value=0)
    )

    print("\nSaved files:")
    print(csv_path)
    print(json_path)
    print(log_path)


if __name__ == "__main__":
    asyncio.run(main())
