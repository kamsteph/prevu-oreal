"""A forecast without a hidden state: recent days and drivers go straight in."""

from typing import Self

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prevu.intake.daily_log import PersonHistory
from prevu.prediction.baselines import flare_days
from prevu.prediction.drivers import DRIVER_NAMES, HORIZONS, drivers_ahead

RECENT_WINDOWS = (3, 7, 28)


class LogisticForecast:
    """One logistic regression per horizon, shared by everyone."""

    def __init__(self, driver_names: tuple[str, ...] = DRIVER_NAMES) -> None:
        self._driver_names = driver_names

    def fit(self, histories: list[PersonHistory]) -> Self:
        inputs = [self._describe_days(history) for history in histories]
        self._models = []
        for column, horizon in enumerate(HORIZONS):
            days = np.concatenate([days[:-horizon, column] for days in inputs])
            flares = np.concatenate([flare_days(h)[horizon:] for h in histories])
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            self._models.append(model.fit(days, flares))
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        days = self._describe_days(history)
        return np.column_stack(
            [
                model.predict_proba(days[:, column])[:, 1]
                for column, model in enumerate(self._models)
            ]
        )

    def _describe_days(self, history: PersonHistory) -> np.ndarray:
        """Give the inputs of each day and horizon."""
        levels = np.array([log.flare_level for log in history.logs], dtype=float)
        recent_levels = [levels] + [
            _recent_average(levels, window) for window in RECENT_WINDOWS
        ]
        shared = np.repeat(
            np.column_stack(recent_levels)[:, None, :], len(HORIZONS), axis=1
        )
        return np.concatenate(
            [shared, drivers_ahead(history, self._driver_names)], axis=2
        )


def _recent_average(values: np.ndarray, window: int) -> np.ndarray:
    return np.array(
        [
            values[max(0, day + 1 - window) : day + 1].mean()
            for day in range(len(values))
        ]
    )
