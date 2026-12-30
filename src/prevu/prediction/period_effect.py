"""Question 1: is a person's skin worse in the week before their period?"""

from dataclasses import dataclass

import numpy as np

from prevu.intake.daily_log import PersonHistory
from prevu.prediction.flares import flare_days

DAYS_BEFORE_PERIOD = range(1, 8)
OTHER_CYCLE_DAYS = range(6, 21)
DAYS_BETWEEN_PERIODS = 10
MIN_DAYS_PER_PART = 2
RESAMPLINGS = 5000


@dataclass(frozen=True)
class PeriodEffect:
    """Change in the share of flare days before a period, with its 95% margin."""

    people: int
    change: float
    low: float
    high: float


def measure_period_effect(histories: list[PersonHistory]) -> PeriodEffect:
    """Compare each person with themselves, then average over people."""
    changes = np.array(
        [
            change
            for history in histories
            if (change := _personal_change(history)) is not None
        ]
    )
    if len(changes) == 0:
        raise ValueError("Nobody rated enough days around their periods")
    drawn = np.random.default_rng(2).choice(changes, (RESAMPLINGS, len(changes)))
    low, high = np.percentile(drawn.mean(axis=1), [2.5, 97.5])
    return PeriodEffect(len(changes), float(changes.mean()), float(low), float(high))


def _personal_change(history: PersonHistory) -> float | None:
    """Give None when the person rated too few days to be compared."""
    starts = _period_starts(history)
    before, others = [], []
    for day, flare in enumerate(flare_days(history)):
        if np.isnan(flare):
            continue
        days_to_next = min(
            (start - day for start in starts if start >= day), default=None
        )
        days_since_last = min(
            (day - start for start in starts if start <= day), default=None
        )
        if days_to_next in DAYS_BEFORE_PERIOD:
            before.append(flare)
        elif days_since_last in OTHER_CYCLE_DAYS and days_to_next != 0:
            others.append(flare)
    if min(len(before), len(others)) < MIN_DAYS_PER_PART:
        return None
    return float(np.mean(before) - np.mean(others))


def _period_starts(history: PersonHistory) -> list[int]:
    """Find the first day of each period. A long gap means a new period."""
    period_days = [day for day, log in enumerate(history.logs) if log.has_period]
    return [
        day
        for position, day in enumerate(period_days)
        if position == 0 or day - period_days[position - 1] > DAYS_BETWEEN_PERIODS
    ]
