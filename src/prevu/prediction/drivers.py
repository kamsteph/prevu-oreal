"""Turns logs into the numbers that push the skin up or down.

A driver for a given day only uses what the person had reported by the day the
forecast is made, so a forecast can never look into the future.
"""

import math

import numpy as np

from prevu.intake.cycle import expected_cycle_day, is_premenstrual
from prevu.intake.daily_log import (
    ENOUGH_SLEEP_HOURS,
    NEUTRAL_STRESS,
    DailyLog,
    PersonHistory,
)

HORIZONS = (1, 2, 3)
DRIVER_NAMES = ("premenstrual", "stress", "short_sleep", "new_retinoid", "lightening")

RECENT_DAYS = 14
RETINOID_ADAPTATION_DAYS = 14
EXPOSURE_KEPT = 0.95


def drivers_ahead(
    history: PersonHistory, driver_names: tuple[str, ...] = DRIVER_NAMES
) -> np.ndarray:
    """Give the drivers expected 1, 2 and 3 days after each day.

    The result has one row per day, one column per horizon and one value per driver.
    """
    columns = {
        "premenstrual": _premenstrual_ahead(history),
        "stress": _habit_ahead([log.stress - NEUTRAL_STRESS for log in history.logs]),
        "short_sleep": _habit_ahead(
            [max(0.0, ENOUGH_SLEEP_HOURS - log.sleep_hours) for log in history.logs]
        ),
        "new_retinoid": _retinoid_ahead(history.logs),
        "lightening": _lightening_ahead(history.logs),
    }
    return np.stack([columns[name] for name in driver_names], axis=-1)


def _premenstrual_ahead(history: PersonHistory) -> np.ndarray:
    length = history.usual_cycle_length
    return np.array(
        [
            [
                float(
                    is_premenstrual(
                        expected_cycle_day(log.cycle_day, length, horizon), length
                    )
                )
                for horizon in HORIZONS
            ]
            for log in history.logs
        ]
    )


def _habit_ahead(values: list[float]) -> np.ndarray:
    """Use today's value for tomorrow, then the person's recent average."""
    ahead = np.empty((len(values), len(HORIZONS)))
    for day in range(len(values)):
        recent = values[max(0, day + 1 - RECENT_DAYS) : day + 1]
        ahead[day] = np.mean(recent)
        ahead[day, 0] = values[day]
    return ahead


def _retinoid_ahead(logs: tuple[DailyLog, ...]) -> np.ndarray:
    ahead = np.zeros((len(logs), len(HORIZONS)))
    first_day = None
    for day, log in enumerate(logs):
        if not log.uses_retinoid:
            continue
        # Use since the first log means the skin has probably adapted already.
        if first_day is None:
            first_day = day if day > 0 else -math.inf
        for column, horizon in enumerate(HORIZONS):
            days_of_use = day + horizon - 1 - first_day
            ahead[day, column] = math.exp(-days_of_use / RETINOID_ADAPTATION_DAYS)
    return ahead


def _lightening_ahead(logs: tuple[DailyLog, ...]) -> np.ndarray:
    """Follow exposure, which builds up and fades slowly."""
    ahead = np.zeros((len(logs), len(HORIZONS)))
    used_at_start = bool(logs and logs[0].uses_lightening_product)
    exposure = 1.0 if used_at_start else 0.0
    for day, log in enumerate(logs):
        use = float(bool(log.uses_lightening_product))
        exposure = EXPOSURE_KEPT * exposure + (1 - EXPOSURE_KEPT) * use
        expected = exposure
        for column in range(len(HORIZONS)):
            ahead[day, column] = expected
            expected = EXPOSURE_KEPT * expected + (1 - EXPOSURE_KEPT) * use
    return ahead
