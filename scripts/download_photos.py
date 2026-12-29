"""Downloads the SCIN photos needed for the light test into data/, never to GitHub."""

import urllib.error
import urllib.request
from pathlib import Path

from prevu.dataset.photo_selection import select_cases

SCIN_FOLDER = Path("data/scin")
SCIN_ADDRESS = "https://storage.googleapis.com/dx-scin-public-data/"
BANDS = ("light", "medium")
CASES_PER_BAND = 100
MAX_MEGABYTES = 1000
TIMEOUT_SECONDS = 60
BYTES_IN_A_MEGABYTE = 1_000_000


def main() -> None:
    cases = select_cases(
        SCIN_FOLDER / "dataset_scin_cases.csv",
        SCIN_FOLDER / "prepared_cases.csv",
        BANDS,
        CASES_PER_BAND,
    )
    photos = [photo for case in cases for photo in case.photos]
    downloaded_bytes, missing = 0, []
    for number, photo in enumerate(photos, start=1):
        target = SCIN_FOLDER / photo
        if not target.exists():
            try:
                downloaded_bytes += download(SCIN_ADDRESS + photo, target)
            except urllib.error.HTTPError as error:
                missing.append(f"{photo} ({error.code})")
        megabytes = downloaded_bytes / BYTES_IN_A_MEGABYTE
        if number % 20 == 0:
            print(f"{number} of {len(photos)} photos, {megabytes:.0f} MB downloaded")
        if megabytes > MAX_MEGABYTES:
            print(f"Stopped at {MAX_MEGABYTES} MB to protect your disk.")
            break
    print(f"Done. {len(missing)} photos could not be found.", *missing, sep="\n")


def download(address: str, target: Path) -> int:
    """Save one photo and return its size. An interrupted download leaves no photo."""
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = target.with_suffix(".part")
    with urllib.request.urlopen(address, timeout=TIMEOUT_SECONDS) as answer:
        unfinished.write_bytes(answer.read())
    unfinished.replace(target)
    return target.stat().st_size


if __name__ == "__main__":
    main()
