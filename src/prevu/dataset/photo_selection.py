"""Chooses a small, balanced set of SCIN photos for the light test."""

import csv
import random
from dataclasses import dataclass
from pathlib import Path

from prevu.dataset.scin import PHOTO_COLUMNS

SELECTION_SEED = 42
BODY_PART_PREFIX = "body_parts_"
# No faces, for privacy, and no intimate areas.
ALLOWED_BODY_PARTS = frozenset(
    {"body_parts_arm", "body_parts_leg", "body_parts_back_of_hand"}
)


@dataclass(frozen=True)
class SelectedCase:
    case_id: str
    band: str
    photos: tuple[str, ...]


def select_cases(
    cases_path: Path, prepared_path: Path, bands: tuple[str, ...], cases_per_band: int
) -> list[SelectedCase]:
    """Draw the same number of cases in each tone band, alternating the bands."""
    band_by_case = _read_agreed_bands(prepared_path)
    candidates: dict[str, list[SelectedCase]] = {band: [] for band in bands}
    with cases_path.open(encoding="utf-8", newline="") as table:
        for row in csv.DictReader(table):
            band = band_by_case.get(row["case_id"])
            photos = tuple(
                dict.fromkeys(row[column] for column in PHOTO_COLUMNS if row[column])
            )
            if band in candidates and len(photos) >= 2 and _shows_allowed_parts(row):
                candidates[band].append(SelectedCase(row["case_id"], band, photos[:2]))

    draw = random.Random(SELECTION_SEED)
    chosen = [
        draw.sample(cases, min(cases_per_band, len(cases)))
        for cases in candidates.values()
    ]
    return [case for pair in zip(*chosen, strict=False) for case in pair]


def _read_agreed_bands(prepared_path: Path) -> dict[str, str]:
    with prepared_path.open(encoding="utf-8", newline="") as table:
        return {
            row["case_id"]: row["band"]
            for row in csv.DictReader(table)
            if row["reliability"] == "agreed"
        }


def _shows_allowed_parts(row: dict[str, str]) -> bool:
    shown = {
        column
        for column, value in row.items()
        if column.startswith(BODY_PART_PREFIX) and value == "YES"
    }
    return bool(shown) and shown <= ALLOWED_BODY_PARTS
