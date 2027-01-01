
import json
import pandas as pd

from pathlib import Path
from src.utils.paths import PROJECT_ROOT

SEARCH_DIRS = [
    PROJECT_ROOT / "data" / "external",
    PROJECT_ROOT / "data" / "raw",
    PROJECT_ROOT / "reports"
]

KEYWORDS = [
    "weight",
    "weights",
    "expenditure",
    "relative importance",
    "consumption",
    "basket",
    "ponderation"
]


def inspect_filename(path):

    name = path.name.lower()

    return any(
        keyword in name
        for keyword in KEYWORDS
    )


def inspect_content(path):

    matches = []

    try:

        if path.suffix.lower() == ".csv":

            df = pd.read_csv(path, nrows=5)

            columns = [
                str(col) for col in df.columns
            ]

            for col in columns:

                if any(
                    keyword in col.lower()
                    for keyword in KEYWORDS
                ):
                    matches.append(
                        f"CSV column: {col}"
                    )

        elif path.suffix.lower() == ".json":

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                data = json.load(file)

            def search_json(obj, location="root"):

                if isinstance(obj, dict):

                    for key, value in obj.items():

                        key_text = str(key)

                        if any(
                            keyword in key_text.lower()
                            for keyword in KEYWORDS
                        ):
                            matches.append(
                                f"JSON key: {location}.{key_text}"
                            )

                        search_json(
                            value,
                            f"{location}.{key_text}"
                        )

                elif isinstance(obj, list):

                    for index, value in enumerate(obj[:100]):

                        search_json(
                            value,
                            f"{location}[{index}]"
                        )

                elif isinstance(obj, str):

                    if any(
                        keyword in obj.lower()
                        for keyword in KEYWORDS
                    ):
                        matches.append(
                            f"JSON text: {obj[:150]}"
                        )

            search_json(data)

    except Exception as error:

        matches.append(
            f"Could not inspect content: {error}"
        )

    return matches


def main():

    print("\nCPI WEIGHT AVAILABILITY INSPECTION")
    print("=" * 85)

    files_found = []

    for directory in SEARCH_DIRS:

        if not directory.exists():
            continue

        for path in directory.rglob("*"):

            if not path.is_file():
                continue

            if path.suffix.lower() not in [
                ".csv", ".json", ".xlsx", ".xls"
            ]:
                continue

            files_found.append(path)

    print("Files inspected:", len(files_found))

    relevant_count = 0

    for path in files_found:

        filename_match = inspect_filename(path)

        content_matches = inspect_content(path)

        if filename_match or content_matches:

            relevant_count += 1

            print("\nFILE:", path.relative_to(PROJECT_ROOT))

            if filename_match:
                print("Filename contains a relevant keyword.")

            for match in content_matches[:15]:
                print(" -", match)

    print("\n" + "=" * 85)
    print("Potentially relevant files:", relevant_count)

    print(
        "\nIMPORTANT: Keyword matches are leads, "
        "not confirmation of official CPI weights."
    )


if __name__ == "__main__":
    main()
