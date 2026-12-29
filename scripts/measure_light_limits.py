"""Runs the light test on the photos saved by scripts/download_photos.py."""

from pathlib import Path

from prevu.dataset.photo_selection import select_cases
from prevu.image.light_test import run_light_test

SCIN_FOLDER = Path("data/scin")
BANDS = ("light", "medium")
CASES_PER_BAND = 100


def main() -> None:
    cases = select_cases(
        SCIN_FOLDER / "dataset_scin_cases.csv",
        SCIN_FOLDER / "prepared_cases.csv",
        BANDS,
        CASES_PER_BAND,
    )
    run_light_test(cases, SCIN_FOLDER / "dataset/images")


if __name__ == "__main__":
    main()
