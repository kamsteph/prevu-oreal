import csv
from collections import defaultdict
from pathlib import Path

PHOTO_COLUMNS = ("image_1_path", "image_2_path", "image_3_path")


def read_cases_by_photo(table_path: Path) -> dict[Path, list[str]]:
    """Read which cases contain each photo from the SCIN table."""
    cases_by_photo = defaultdict(list)
    with table_path.open(encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table):
            for column in PHOTO_COLUMNS:
                photo = row[column]
                if photo:
                    cases_by_photo[Path(photo)].append(row["case_id"])
    return dict(cases_by_photo)

def parse_rating(cell: str) -> int | None:
    """Turn a table cell into a rating, or None if it is empty."""
    return int(cell) if cell else None


def read_tone_ratings(
        table_path: Path,
) -> dict[str, tuple[int | None, int | None]]:
    """Read the India and US tone ratings of each case."""
    with table_path.open(encoding="utf-8", newline="") as table:
        return {
            row["case_id"]: (
                parse_rating(row["monk_skin_tone_label_india"]),
                parse_rating(row["monk_skin_tone_label_us"]),
            )
            for row in csv.DictReader(table)
        }