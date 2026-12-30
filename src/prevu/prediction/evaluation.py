"""Scores forecasts on people the model has never seen."""

from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Protocol, Self

import numpy as np

from prevu.intake.daily_log import PersonHistory
from prevu.prediction.flares import HORIZONS, flare_days, rated_pairs

FOLDS = 5
RESAMPLINGS = 2000


class Forecast(Protocol):
    def fit(self, histories: list[PersonHistory]) -> Self:
        """Learn from the training people."""

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        """Give the chance of a flare 1, 2 and 3 days after each day."""


@dataclass(frozen=True)
class ScoredDays:
    """Announced chances and what really happened, for one number of days ahead."""

    chances: np.ndarray
    flares: np.ndarray
    started_in_flare: np.ndarray
    people: np.ndarray
    days_rated: np.ndarray

    def error(self) -> float:
        """Brier score: 0 is perfect, and lower is better."""
        return float(np.mean((self.chances - self.flares) ** 2))

    def flares_announced(self, alert_level: float) -> float:
        """Share of flare days that had an alert."""
        return float(np.mean(self.chances[self.flares == 1] >= alert_level))

    def false_alerts(self, alert_level: float) -> float:
        """Share of alerts that were not followed by a flare."""
        alerts = self.chances >= alert_level
        return float(np.mean(self.flares[alerts] == 0)) if alerts.any() else 0.0

    def keep(self, chosen: np.ndarray) -> "ScoredDays":
        """Keep only the chosen forecasts."""
        return ScoredDays(
            *(getattr(self, field.name)[chosen] for field in fields(self))
        )

    def from_calm_days(self) -> "ScoredDays":
        """Keep the hardest forecasts: those made on a day without a flare."""
        return self.keep(self.started_in_flare == 0)

    def confidence_table(self, groups: int = 5) -> list[tuple[float, float, int]]:
        """Compare the announced chance with the real share, group by group."""
        group = np.minimum((self.chances * groups).astype(int), groups - 1)
        return [
            (
                float(self.chances[group == number].mean()),
                float(self.flares[group == number].mean()),
                int((group == number).sum()),
            )
            for number in range(groups)
            if (group == number).any()
        ]


def score_on_unseen_people(
    make_forecast: Callable[[], Forecast], histories: list[PersonHistory]
) -> dict[int, ScoredDays]:
    """Train on four fifths of the people, score the others, and repeat five times."""
    fold_of_person = np.random.default_rng(0).permutation(len(histories)) % FOLDS
    chances: list[np.ndarray] = [np.empty(0)] * len(histories)
    for fold in range(FOLDS):
        training = [
            history
            for history, own_fold in zip(histories, fold_of_person, strict=True)
            if own_fold != fold
        ]
        forecast = make_forecast().fit(training)
        for person in np.flatnonzero(fold_of_person == fold):
            chances[person] = forecast.forecast_every_day(histories[person])
    return {
        horizon: _collect(chances, histories, column, horizon)
        for column, horizon in enumerate(HORIZONS)
    }


def error_gain(better: ScoredDays, worse: ScoredDays) -> tuple[float, float, float]:
    """Give how much the error drops, with its 95% margin.

    Whole people are drawn again and again, because the days of one person are alike.
    """
    gain = (worse.chances - worse.flares) ** 2 - (better.chances - better.flares) ** 2
    _, person = np.unique(better.people, return_inverse=True)
    gain_per_person = np.bincount(person, gain)
    days_per_person = np.bincount(person)
    drawn = np.random.default_rng(1).integers(
        0, len(days_per_person), (RESAMPLINGS, len(days_per_person))
    )
    gains = gain_per_person[drawn].sum(axis=1) / days_per_person[drawn].sum(axis=1)
    low, high = np.percentile(gains, [2.5, 97.5])
    return float(gain.mean()), float(low), float(high)


def _collect(
    chances: list[np.ndarray],
    histories: list[PersonHistory],
    column: int,
    horizon: int,
) -> ScoredDays:
    """Keep the forecasts that can be checked: both days must be rated."""
    parts = []
    for person, (days, history) in enumerate(zip(chances, histories, strict=True)):
        flares = flare_days(history)
        pairs = rated_pairs(flares, flares, horizon)
        parts.append(
            (
                days[pairs, column],
                flares[pairs + horizon],
                flares[pairs],
                np.full(len(pairs), person),
                np.cumsum(~np.isnan(flares))[pairs],
            )
        )
    return ScoredDays(*map(np.concatenate, zip(*parts, strict=True)))
