"""Simple forecasts. A better model is only useful if it beats these."""

from typing import Self

import numpy as np

from prevu.intake.daily_log import PersonHistory
from prevu.prediction.drivers import HORIZONS

PRIOR_DAYS = 7


def flare_days(history: PersonHistory) -> np.ndarray:
    """Give 1 for each day with a flare and 0 for the others."""
    return np.array([log.is_flare for log in history.logs], dtype=float)


class LikeTodayForecast:
    """Assume the next days will be like today.

    It learns how often a flare follows a flare day, and how often it follows a calm day.
    """

    def fit(self, histories: list[PersonHistory]) -> Self:
        self._chance_after = np.empty((2, len(HORIZONS)))
        for column, horizon in enumerate(HORIZONS):
            today = np.concatenate([flare_days(h)[:-horizon] for h in histories])
            later = np.concatenate([flare_days(h)[horizon:] for h in histories])
            for flare_today in (0, 1):
                self._chance_after[flare_today, column] = later[
                    today == flare_today
                ].mean()
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        return self._chance_after[flare_days(history).astype(int)]


class PersonalAverageForecast:
    """Assume each person keeps their own usual share of flare days."""

    def fit(self, histories: list[PersonHistory]) -> Self:
        self._usual_share = np.concatenate([flare_days(h) for h in histories]).mean()
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        flares_so_far = np.cumsum(flare_days(history))
        days_so_far = np.arange(1, len(history.logs) + 1)
        share = (flares_so_far + PRIOR_DAYS * self._usual_share) / (
            days_so_far + PRIOR_DAYS
        )
        return np.repeat(share[:, None], len(HORIZONS), axis=1)
