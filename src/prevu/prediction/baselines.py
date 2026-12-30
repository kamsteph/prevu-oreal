"""Simple forecasts. A better model is only useful if it beats these."""

from typing import Self

import numpy as np

from prevu.intake.daily_log import FLARE_LEVELS, PersonHistory
from prevu.prediction.flares import (
    HORIZONS,
    flare_days,
    last_known_levels,
    rated_pairs,
)

PRIOR_DAYS = 2


class LikeTodayForecast:
    """Assume the next days depend only on today's level.

    It learns how often a flare follows each level, for each number of days ahead.
    """

    def fit(self, histories: list[PersonHistory]) -> Self:
        flares = np.ones((len(FLARE_LEVELS), len(HORIZONS)))
        days = np.full_like(flares, 2)
        for history in histories:
            levels, real = last_known_levels(history), flare_days(history)
            for column, horizon in enumerate(HORIZONS):
                pairs = rated_pairs(real, real, horizon)
                np.add.at(flares[:, column], levels[pairs], real[pairs + horizon])
                np.add.at(days[:, column], levels[pairs], 1)
        self._chance_after = flares / days
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        return self._chance_after[last_known_levels(history)]


class PersonalAverageForecast:
    """Assume each person keeps their own usual share of flare days."""

    def fit(self, histories: list[PersonHistory]) -> Self:
        self._usual_share = np.nanmean(np.concatenate([*map(flare_days, histories)]))
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        share, _ = personal_share(history, self._usual_share)
        return np.repeat(share[:, None], len(HORIZONS), axis=1)


def personal_share(
    history: PersonHistory, usual_share: float
) -> tuple[np.ndarray, np.ndarray]:
    """Give the person's share of flares so far, and how many days they had rated.

    It starts at the usual share, so one early flare does not count for everything.
    """
    flares = flare_days(history)
    flares_so_far = np.nancumsum(flares)
    days_so_far = np.cumsum(~np.isnan(flares))
    share = (flares_so_far + PRIOR_DAYS * usual_share) / (days_so_far + PRIOR_DAYS)
    return share, days_so_far
