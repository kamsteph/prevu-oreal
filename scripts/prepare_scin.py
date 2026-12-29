from collections import Counter
from pathlib import Path

from prevu.dataset.case_table import build_case_records, write_case_records
from prevu.dataset.scin import read_cases_by_photo, read_tone_ratings

SCIN_FOLDER = Path("data/scin")


def main() -> None:
    """Prepare the SCIN cases for training and testing."""
    ratings_by_case = read_tone_ratings(SCIN_FOLDER / "dataset_scin_labels.csv")
    cases_by_photo = read_cases_by_photo(SCIN_FOLDER / "dataset_scin_cases.csv")

    records = build_case_records(ratings_by_case, cases_by_photo)
    write_case_records(records, SCIN_FOLDER / "prepared_cases.csv")

    print(len(records), "cases saved")
    counts = Counter((record.band, record.fold) for record in records)
    for band in ("light", "medium", "dark", "unclear"):
        print(band, [counts[band, fold] for fold in range(1, 6)])


if __name__ == "__main__":
    main()
