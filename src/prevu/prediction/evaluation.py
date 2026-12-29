"""Scores forecasts on people the model has never seen."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from prevu.intake.daily_log import PersonHistory
from prevu.prediction.baselines import flare_days
from prevu.prediction.drivers import HORIZONS

FIRST_SCORED_DAY = 28


class Forecast(Protocol):
    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        """Give the chance of a flare 1, 2 and 3 days after each day."""


@dataclass(frozen=True)
class ScoredDays:
    """Announced chances and what really happened, for one horizon."""

    chances: np.ndarray
    flares: np.ndarray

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


def score_forecast(
    forecast: Forecast,
    histories: list[PersonHistory],
    first_day: int = FIRST_SCORED_DAY,
) -> dict[int, ScoredDays]:
    """Score each horizon, using forecasts made from a given day of logging onwards."""
    chances = [forecast.forecast_every_day(history) for history in histories]
    flares = [flare_days(history) for history in histories]
    return {
        horizon: ScoredDays(
            np.concatenate([days[first_day:-horizon, column] for days in chances]),
            np.concatenate([days[first_day + horizon :] for days in flares]),
        )
        for column, horizon in enumerate(HORIZONS)
    }
