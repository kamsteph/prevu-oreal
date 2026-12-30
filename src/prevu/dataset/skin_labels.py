"""Chooses the labelled SCIN cases used to compare skin tones."""

import ast
import csv
from dataclasses import dataclass
from pathlib import Path

from prevu.dataset.photo_selection import BODY_PART_PREFIX
from prevu.dataset.scin import PHOTO_COLUMNS

# No faces, for privacy, and no intimate areas.
ALLOWED_BODY_PARTS = frozenset(
    {
        "body_parts_arm",
        "body_parts_leg",
        "body_parts_back_of_hand",
        "body_parts_palm",
        "body_parts_foot_top_or_side",
        "body_parts_foot_sole",
        "body_parts_torso_back",
    }
)
ECZEMA_WORDS = ("eczema", "dermatitis")


@dataclass(frozen=True)
class LabelledCase:
    case_id: str
    band: str
    fold: int
    is_eczema: bool
    photos: tuple[str, ...]


def select_labelled_cases(
    cases_path: Path, prepared_path: Path, labels_path: Path
) -> list[LabelledCase]:
    """Keep cases with an agreed tone, a dermatologist's label and allowed body parts."""
    prepared = _read_by_case(prepared_path)
    labels = _read_by_case(labels_path)
    chosen = []
    for case_id, row in _read_by_case(cases_path).items():
        tone = prepared.get(case_id)
        main_label = find_main_label(labels[case_id]["weighted_skin_condition_label"])
        if (
            tone is None
            or tone["reliability"] != "agreed"
            or main_label is None
            or not _shows_allowed_parts(row)
        ):
            continue
        photos = dict.fromkeys(row[column] for column in PHOTO_COLUMNS if row[column])
        chosen.append(
            LabelledCase(
                case_id,
                tone["band"],
                int(tone["fold"]),
                is_eczema(main_label),
                tuple(photos),
            )
        )
    return chosen


def find_main_label(cell: str) -> str | None:
    """Read a cell like "{'Eczema': 0.6, 'Tinea': 0.4}" and give the heaviest name."""
    weights = ast.literal_eval(cell) if cell else {}
    return max(weights, key=weights.get) if weights else None


def is_eczema(label: str) -> bool:
    return any(word in label.lower() for word in ECZEMA_WORDS)


def _read_by_case(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as table:
        return {row["case_id"]: row for row in csv.DictReader(table)}


def _shows_allowed_parts(row: dict[str, str]) -> bool:
    shown = {
        column
        for column, value in row.items()
        if column.startswith(BODY_PART_PREFIX) and value == "YES"
    }
    return bool(shown) and shown <= ALLOWED_BODY_PARTS
