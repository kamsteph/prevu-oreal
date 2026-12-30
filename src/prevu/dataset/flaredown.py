"""Reads the real daily logs of the Flaredown app, for people with a skin problem.

Source: "Chronic illness: symptoms, treatments and triggers" on Kaggle, under the
CC BY-NC-SA 4.0 licence (non-commercial). The file must never go on GitHub.
"""

import csv
import re
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from prevu.intake.daily_log import FLARE_LEVELS, DailyLog, PersonHistory

ANY_SKIN_PROBLEM = re.compile(
    r"acne|pimple|breakout|eczema|dermatit|psoriasis|rosacea|hidradenitis|urticaria"
    r"|hives|\bitch|\brash|dry skin|flaky|red skin|facial redness|spots on skin"
    r"|skin (irrit|redness|pain|lesion)",
    re.IGNORECASE,
)
ACNE = re.compile(r"acne|pimple|breakout", re.IGNORECASE)
NOT_SKIN = re.compile(
    r"\b(eyes?|nose|throat|ears?|palate|mouth|gums|anal|bum|vagina\w*|vulva\w*|privates)\b",
    re.IGNORECASE,
)
PERIOD = re.compile(r"^(on |my )?period$|menstruat", re.IGNORECASE)
RATED_TYPES = {"Condition", "Symptom"}


def read_histories(
    path: Path, skin_problem: re.Pattern[str] = ANY_SKIN_PROBLEM
) -> list[PersonHistory]:
    """Give one history per person who rated the chosen skin problem."""
    levels: dict[str, dict[date, int]] = defaultdict(dict)
    periods: dict[str, dict[date, bool]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            person, name = row["user_id"], row["trackable_name"]
            if row["trackable_type"] == "Tag" and PERIOD.search(name):
                periods[person][_read_day(row)] = True
            elif _is_skin_rating(row, skin_problem):
                day, level = _read_day(row), int(float(row["trackable_value"]))
                levels[person][day] = max(level, levels[person].get(day, 0))
    return [
        PersonHistory(person, _fill_calendar(days, periods.get(person, {})))
        for person, days in levels.items()
    ]


def _is_skin_rating(row: dict[str, str], skin_problem: re.Pattern[str]) -> bool:
    name = row["trackable_name"]
    return (
        row["trackable_type"] in RATED_TYPES
        and bool(skin_problem.search(name))
        and not NOT_SKIN.search(name)
        and _is_level(row["trackable_value"])
    )


def _is_level(value: str) -> bool:
    try:
        return float(value) in FLARE_LEVELS
    except ValueError:
        return False


def _read_day(row: dict[str, str]) -> date:
    return date.fromisoformat(row["checkin_date"])


def _fill_calendar(
    levels: dict[date, int], periods: dict[date, bool]
) -> tuple[DailyLog, ...]:
    """Write one log per day, from the first rating to the last one."""
    first_day, last_day = min(levels), max(levels)
    calendar = (
        first_day + timedelta(days=number)
        for number in range((last_day - first_day).days + 1)
    )
    return tuple(
        DailyLog(flare_level=levels.get(day), has_period=day in periods)
        for day in calendar
    )
