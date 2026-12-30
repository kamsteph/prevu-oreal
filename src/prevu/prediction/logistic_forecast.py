"""Combines today's level with the person's own share of flares."""

from typing import Self

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prevu.intake.daily_log import FLARE_LEVELS, PersonHistory
from prevu.prediction.baselines import personal_share
from prevu.prediction.flares import (
    HORIZONS,
    flare_days,
    last_known_levels,
    rated_pairs,
)
from prevu.prediction.period_effect import describe_cycle


class LogisticForecast:
    """One logistic regression per number of days ahead, shared by everyone."""

    def __init__(self, include_cycle: bool = False) -> None:
        self._include_cycle = include_cycle

    def fit(self, histories: list[PersonHistory]) -> Self:
        flares = [flare_days(history) for history in histories]
        self._usual_share = np.nanmean(np.concatenate(flares))
        self._models = []
        for horizon in HORIZONS:
            days = [self._describe_days(history, horizon) for history in histories]
            pairs = [rated_pairs(real, real, horizon) for real in flares]
            inputs = [day[pair] for day, pair in zip(days, pairs, strict=True)]
            answers = [
                real[pair + horizon] for real, pair in zip(flares, pairs, strict=True)
            ]
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            self._models.append(
                model.fit(np.concatenate(inputs), np.concatenate(answers))
            )
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        return np.column_stack(
            [
                model.predict_proba(self._describe_days(history, horizon))[:, 1]
                for horizon, model in zip(HORIZONS, self._models, strict=True)
            ]
        )

    def export(self) -> dict[str, object]:
        """Give the learned numbers, so the demo page can make the same forecast."""
        models = []
        for model in self._models:
            scaler, regression = model[0], model[-1]
            models.append(
                {
                    "means": scaler.mean_.tolist(),
                    "scales": scaler.scale_.tolist(),
                    "weights": regression.coef_[0].tolist(),
                    "start": float(regression.intercept_[0]),
                }
            )
        return {"usualShare": float(self._usual_share), "models": models}

    def _describe_days(self, history: PersonHistory, horizon: int) -> np.ndarray:
        """Describe each day. The share counts more once many days are rated."""
        levels = last_known_levels(history)
        reached = [levels >= level for level in FLARE_LEVELS[1:]]
        share, days_so_far = personal_share(history, self._usual_share)
        columns = [*reached, logit(share), logit(share) * np.log(days_so_far)]
        if self._include_cycle:
            columns.extend(describe_cycle(history, horizon))
        return np.column_stack(columns)
