"""A stronger model with more inputs. It checks that the simple forecast is enough."""

from typing import Self

import numpy as np
from scipy.special import logit
from sklearn.ensemble import HistGradientBoostingClassifier

from prevu.intake.daily_log import PersonHistory
from prevu.prediction.baselines import personal_share
from prevu.prediction.flares import (
    HORIZONS,
    flare_days,
    flare_levels,
    last_known_levels,
    rated_pairs,
)

PREVIOUS_DAYS = 7


class BoostedForecast:
    """Many small decision trees, free to find curves and combinations."""

    def fit(self, histories: list[PersonHistory]) -> Self:
        flares = [flare_days(history) for history in histories]
        self._usual_share = np.nanmean(np.concatenate(flares))
        days = [self._describe_days(history) for history in histories]
        self._models = []
        for horizon in HORIZONS:
            pairs = [rated_pairs(real, real, horizon) for real in flares]
            inputs = [day[pair] for day, pair in zip(days, pairs, strict=True)]
            answers = [
                real[pair + horizon] for real, pair in zip(flares, pairs, strict=True)
            ]
            model = HistGradientBoostingClassifier(
                learning_rate=0.04,
                max_iter=150,
                max_leaf_nodes=8,
                min_samples_leaf=60,
                l2_regularization=5,
                random_state=0,
            )
            self._models.append(
                model.fit(np.concatenate(inputs), np.concatenate(answers))
            )
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        days = self._describe_days(history)
        return np.column_stack(
            [model.predict_proba(days)[:, 1] for model in self._models]
        )

    def _describe_days(self, history: PersonHistory) -> np.ndarray:
        """Give today's level, the person's share, and the seven days before."""
        levels = flare_levels(history)
        share, days_so_far = personal_share(history, self._usual_share)
        padded = np.concatenate([np.full(PREVIOUS_DAYS, np.nan), levels])
        previous = np.lib.stride_tricks.sliding_window_view(padded, PREVIOUS_DAYS)
        return np.column_stack(
            [
                last_known_levels(history),
                logit(share),
                np.log(days_so_far),
                previous[: len(levels)],
            ]
        )
