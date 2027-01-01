
import asyncio
import json

from fastmcp import Client
from src.utils.paths import EXTERNAL_DATA_DIR

SERVER_URL = "https://mcp.mospi.gov.in/"


async def main():

    print("Retrieving CPI group metadata...")

    async with Client(SERVER_URL) as client:

        result = await client.call_tool(
            "get_metadata",
            {
                "dataset": "CPI",
                "base_year": "2012",
                "level": "Group",
                "series": "Current",
                "user_query": (
                    "Food price inflation analysis for "
                    "Uttar Pradesh, rural and urban areas, "
                    "January 2015 to December 2025."
                )
            }
        )

        metadata = result.structured_content

        if metadata is None:
            metadata = {
                "content": [
                    getattr(item, "text", str(item))
                    for item in result.content
                ]
            }

        EXTERNAL_DATA_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        output_file = (
            EXTERNAL_DATA_DIR /
            "cpi_2012_group_metadata.json"
        )

        with open(
            output_file,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                metadata,
                file,
                indent=4,
                ensure_ascii=False,
                default=str
            )

        print("\nMetadata retrieved successfully!")
        print(f"Saved to: {output_file}")

        print("\nMETADATA DETAILS:")
        print(json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
            default=str
        )[:12000])


if __name__ == "__main__":
    asyncio.run(main())
