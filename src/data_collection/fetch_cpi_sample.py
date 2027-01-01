
import asyncio
import json
import pandas as pd

from fastmcp import Client
from src.utils.paths import RAW_DATA_DIR

SERVER_URL = "https://mcp.mospi.gov.in/"

USER_QUERY = (
    "Retrieve monthly 2012-base Consumer Food Price Index "
    "observations for Uttar Pradesh, rural and urban sectors, "
    "for calendar year 2015."
)


async def main():

    print("Connecting to MoSPI...")

    filters = {
        "base_year": "2012",
        "series": "Current",
        "year": "2015",
        "state_code": "9",
        "sector_code": "1,2",
        "group_code": "7",
        "limit": "100",
        "page": "1",
        "Format": "JSON"
    }

    async with Client(SERVER_URL) as client:

        result = await client.call_tool(
            "get_data",
            {
                "dataset": "CPI",
                "filters": filters,
                "user_query": USER_QUERY
            }
        )

        if result.is_error:
            print("MoSPI returned an error:")
            print(result.content)
            return

        payload = result.structured_content

        if payload is None:
            for item in result.content:
                text = getattr(item, "text", None)
                if text:
                    try:
                        payload = json.loads(text)
                        break
                    except json.JSONDecodeError:
                        continue

        if payload is None:
            print("Could not interpret the API response.")
            print(result.content)
            return

        RAW_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        json_path = RAW_DATA_DIR / "cpi_cfpi_up_2015.json"

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                payload,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        records = payload.get("data", [])

        if isinstance(records, dict):
            records = records.get("data", [])

        if isinstance(records, list) and records:

            df = pd.DataFrame(records)

            csv_path = RAW_DATA_DIR / "cpi_cfpi_up_2015.csv"

            df.to_csv(csv_path, index=False)

            print("\nDATA RETRIEVED SUCCESSFULLY!")
            print("Total records:", len(df))
            print("\nColumns:")
            print(df.columns.tolist())
            print("\nFirst five records:")
            print(df.head().to_string(index=False))
            print("\nSaved files:")
            print(json_path)
            print(csv_path)

        else:
            print("\nAPI response saved, but no tabular records found.")
            print(json.dumps(payload, indent=2, ensure_ascii=False)[:5000])


if __name__ == "__main__":
    asyncio.run(main())
