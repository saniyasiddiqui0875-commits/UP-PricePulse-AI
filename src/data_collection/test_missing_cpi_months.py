import asyncio
import json
from fastmcp import Client

SERVER_URL = "https://mcp.mospi.gov.in/"

MISSING_MONTHS = {
    3: "March",
    4: "April",
    5: "May",
    6: "June",
    7: "July"
}

SECTORS = {
    "1": "Rural",
    "2": "Urban"
}


async def main():

    async with Client(SERVER_URL) as client:

        for sector_code, sector_name in SECTORS.items():

            print(f"\n--- {sector_name} ---")

            for month_code, month_name in MISSING_MONTHS.items():

                filters = {
                    "base_year": "2012",
                    "series": "Current",
                    "year": "2020",
                    "month_code": str(month_code),
                    "state_code": "9",
                    "sector_code": sector_code,
                    "group_code": "1",
                    "limit": "100",
                    "page": "1",
                    "Format": "JSON"
                }

                result = await client.call_tool(
                    "get_data",
                    {
                        "dataset": "CPI",
                        "filters": filters,
                        "user_query": (
                            f"Retrieve Uttar Pradesh {sector_name} "
                            f"Food and Beverages CPI for "
                            f"{month_name} 2020."
                        )
                    }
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
                                pass

                records = []

                if isinstance(payload, dict):
                    records = payload.get("data", [])
                    if isinstance(records, dict):
                        records = records.get("data", [])

                count = len(records) if isinstance(records, list) else 0

                message = (
                    payload.get("msg", "No message")
                    if isinstance(payload, dict)
                    else "Unexpected response"
                )

                print(
                    f"{month_name}: {count} records | {message}"
                )


if __name__ == "__main__":
    asyncio.run(main())