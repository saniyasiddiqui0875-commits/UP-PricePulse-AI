
import asyncio
from fastmcp import Client

SERVER_URL = "https://mcp.mospi.gov.in/"


async def main():

    print("Retrieving CPI base-year information...")

    try:
        async with Client(SERVER_URL) as client:

            result = await client.call_tool(
                "get_indicators",
                {
                    "dataset": "CPI",
                    "user_query": (
                        "Analyse food price inflation "
                        "in Uttar Pradesh from 2015 to 2025, "
                        "comparing rural and urban areas."
                    )
                }
            )

            print("\nCPI BASE YEARS:")
            print(result)

    except Exception as error:
        print(f"\nError: {error}")


if __name__ == "__main__":
    asyncio.run(main())
