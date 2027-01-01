
import asyncio
from fastmcp import Client

SERVER_URL = "https://mcp.mospi.gov.in/"

TESTS = [
    ("UP Rural CFPI", "9", "1", "7"),
    ("UP Urban CFPI", "9", "2", "7"),
    ("UP Combined CFPI", "9", "3", "7"),
    ("All India Rural CFPI", "99", "1", "7"),
    ("All India Urban CFPI", "99", "2", "7"),
    ("UP Rural Food and Beverages", "9", "1", "1"),
    ("UP Urban Food and Beverages", "9", "2", "1"),
]


async def main():

    async with Client(SERVER_URL) as client:

        for name, state, sector, group in TESTS:

            filters = {
                "base_year": "2012",
                "series": "Current",
                "year": "2015",
                "state_code": state,
                "sector_code": sector,
                "group_code": group,
                "limit": "10",
                "page": "1",
                "Format": "JSON"
            }

            print("\n" + "=" * 45)
            print(name)

            result = await client.call_tool(
                "get_data",
                {
                    "dataset": "CPI",
                    "filters": filters,
                    "user_query": name
                }
            )

            payload = result.structured_content or {}
            rows = payload.get("data", [])

            print("Message:", payload.get("msg"))

            if isinstance(rows, list):
                print("Records:", len(rows))

                for row in rows[:2]:
                    print(row)


if __name__ == "__main__":
    asyncio.run(main())
