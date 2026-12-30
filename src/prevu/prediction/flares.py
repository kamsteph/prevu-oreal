"""What every forecast shares: the days ahead, and the ratings as numbers."""

import numpy as np

from prevu.intake.daily_log import FIRST_FLARE_LEVEL, PersonHistory

HORIZONS = (1, 2, 3)


def flare_levels(history: PersonHistory) -> np.ndarray:
    """Give the level of each day, or NaN when the person did not rate it."""
    return np.array(
        [
            np.nan if log.flare_level is None else log.flare_level
            for log in history.logs
        ],
        dtype=float,
    )


def flare_days(history: PersonHistory) -> np.ndarray:
    """Give 1 for a flare, 0 for a calm day and NaN for a day without a rating."""
    levels = flare_levels(history)
    return np.where(np.isnan(levels), np.nan, levels >= FIRST_FLARE_LEVEL)


def last_known_levels(history: PersonHistory) -> np.ndarray:
    """Repeat the latest rating on days without one. A history starts with a rating."""
    levels = flare_levels(history)
    rated_days = np.where(np.isnan(levels), 0, np.arange(len(levels)))
    return levels[np.maximum.accumulate(rated_days)].astype(int)


def rated_pairs(today: np.ndarray, later: np.ndarray, horizon: int) -> np.ndarray:
    """Find the days that are rated and followed by a rated day at this horizon."""
    return np.flatnonzero(~np.isnan(today[:-horizon]) & ~np.isnan(later[horizon:]))
