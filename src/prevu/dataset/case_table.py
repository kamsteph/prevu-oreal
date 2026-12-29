import csv
from dataclasses import astuple, dataclass, fields
from pathlib import Path

from prevu.dataset.duplicates import find_shared_photos, group_cases
from prevu.dataset.skin_tone import find_tone_band, resolve_skin_tone
from prevu.dataset.splits import assign_folds

UNCLEAR_BAND = "unclear"


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    tone: float | None
    reliability: str
    band: str
    group: int
    fold: int


def build_case_records(
    ratings_by_case: dict[str, tuple[int | None, int | None]],
    cases_by_photo: dict[Path, list[str]],
) -> list[CaseRecord]:
    """Join the tone, group and fold of each case."""
    estimates = {
        case_id: resolve_skin_tone(india_rating, us_rating)
        for case_id, (india_rating, us_rating) in ratings_by_case.items()
    }
    bands = {
        case_id: UNCLEAR_BAND
        if estimate.tone is None
        else find_tone_band(estimate.tone).value
        for case_id, estimate in estimates.items()
    }
    linked_cases = list(find_shared_photos(cases_by_photo).values())
    groups = group_cases(list(ratings_by_case), linked_cases)
    folds = assign_folds(bands, groups)

    return [
        CaseRecord(
            case_id=case_id,
            tone=estimate.tone,
            reliability=estimate.reliability.value,
            band=bands[case_id],
            group=groups[case_id],
            fold=folds[case_id],
        )
        for case_id, estimate in estimates.items()
    ]


def write_case_records(records: list[CaseRecord], table_path: Path) -> None:
    """Save the records as a CSV table."""
    with table_path.open("w", encoding="utf-8", newline="") as table:
        writer = csv.writer(table)
        writer.writerow(field.name for field in fields(CaseRecord))
        writer.writerows(astuple(record) for record in records)
