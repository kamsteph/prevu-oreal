import csv
from pathlib import Path

PHOTO_COLUMNS = ("image_1_path", "image_2_path", "image_3_path")


def read_case_by_photo(table_path: Path) -> dict[Path, str]:
    """Read which case each photo belongs to from the SCIN table."""
    case_by_photo = {}
    with table_path.open(encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table):
            for column in PHOTO_COLUMNS:
                photo = row[column]
                if photo:
                    case_by_photo[Path(photo)] = row['case_id']
    return case_by_photo