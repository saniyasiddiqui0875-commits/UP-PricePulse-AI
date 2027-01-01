
import asyncio
from fastmcp import Client

SERVER_URL = "https://mcp.mospi.gov.in/"


async def main():

    print("Connecting to official MoSPI MCP server...")

    try:
        async with Client(SERVER_URL) as client:

            print("Connection established!")

            result = await client.call_tool(
                "list_datasets",
                {}
            )

            print("\nAvailable MoSPI datasets:")
            print(result)

    except Exception as error:
        print("\nConnection failed!")
        print(f"Error: {error}")


if __name__ == "__main__":
    asyncio.run(main())
