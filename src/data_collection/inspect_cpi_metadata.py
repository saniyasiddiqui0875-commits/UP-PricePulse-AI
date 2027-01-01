
import json

import esankhyiki

from src.utils.paths import EXTERNAL_DATA_DIR


def main():

    print("Connecting to MoSPI CPI data...")

    # Request CPI group-level metadata
    metadata = esankhyiki.get_metadata(
        "CPI",
        base_year="2012",
        level="Group",
        series="Current"
    )

    # Save metadata locally
    EXTERNAL_DATA_DIR.mkdir(parents=True, exist_ok=True)

    output_file = (
        EXTERNAL_DATA_DIR /
        "cpi_2012_group_metadata.json"
    )

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
            default=str
        )

    print("\nMetadata retrieved successfully!")
    print(f"Saved at: {output_file}")

    print("\nAVAILABLE DATA FILTERS:")

    print(json.dumps(
        metadata,
        indent=2,
        ensure_ascii=False,
        default=str
    )[:8000])


if __name__ == "__main__":
    main()
