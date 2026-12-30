"""The world model: a Bayesian state-space model of the skin.

Each person has a hidden inflammation, and their own usual irritation:

    inflammation tomorrow = kept share x inflammation today
                            + usual irritation + chance
    reported level        = inflammation + reporting error

A new person starts like the average person. Every rating then corrects the model,
with a Kalman filter. On a day without a rating it predicts but does not correct.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from prevu.intake.daily_log import FIRST_FLARE_LEVEL, PersonHistory
from prevu.prediction.flares import HORIZONS, flare_levels

FLARE_THRESHOLD = FIRST_FLARE_LEVEL - 0.5
FIRST_INFLAMMATION = 1.5
FIRST_INFLAMMATION_VARIANCE = 1.5
MAX_TRAINING_STEPS = 60
PEOPLE_PER_BATCH = 200
FIRST_GUESS = np.array([1.0, 0.3, -3.0, -2.0, -2.0])


@dataclass(frozen=True)
class Population:
    """What the model has learned about people in general."""

    kept_share: float
    usual_irritation: float
    irritation_variance: float
    chance_variance: float
    reporting_variance: float


@dataclass(frozen=True)
class Belief:
    """What the model thinks, one row per person: inflammation, then irritation."""

    mean: np.ndarray
    covariance: np.ndarray


class StateSpaceForecast:
    """Follows the hidden state of the skin and rolls it forward."""

    def __init__(self, max_training_steps: int = MAX_TRAINING_STEPS) -> None:
        self._max_training_steps = max_training_steps

    def fit(self, histories: list[PersonHistory]) -> Self:
        """Learn the population that makes the training ratings most likely."""
        batches = _make_batches(histories)
        ratings = sum(int(np.sum(~np.isnan(levels))) for levels in batches)

        def surprise(parameters: np.ndarray) -> float:
            population = _unpack(parameters)
            return (
                sum(_filter_ratings(population, levels)[1] for levels in batches)
                / ratings
            )

        result = minimize(
            surprise,
            FIRST_GUESS,
            method="L-BFGS-B",
            options={"maxiter": self._max_training_steps},
        )
        self.population = _unpack(result.x)
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        beliefs, _ = _filter_ratings(self.population, flare_levels(history)[None, :])
        return np.array([self._roll_forward(belief) for belief in beliefs])

    def _roll_forward(self, belief: Belief) -> list[float]:
        chances = []
        for _ in HORIZONS:
            belief = _next_day(self.population, belief)
            spread = np.sqrt(
                belief.covariance[0, 0, 0] + self.population.reporting_variance
            )
            chances.append(norm.sf((FLARE_THRESHOLD - belief.mean[0, 0]) / spread))
        return chances


def _filter_ratings(
    population: Population, levels: np.ndarray
) -> tuple[list[Belief], float]:
    """Read the ratings day by day. Return each day's belief and the total surprise."""
    belief = _first_belief(population, people=len(levels))
    beliefs, surprise = [], 0.0
    for day in range(levels.shape[1]):
        if day > 0:
            belief = _next_day(population, belief)
        belief, day_surprise = _correct(population, belief, levels[:, day])
        beliefs.append(belief)
        surprise += day_surprise
    return beliefs, surprise


def _first_belief(population: Population, people: int) -> Belief:
    mean = np.array([FIRST_INFLAMMATION, population.usual_irritation])
    covariance = np.diag([FIRST_INFLAMMATION_VARIANCE, population.irritation_variance])
    return Belief(np.tile(mean, (people, 1)), np.tile(covariance, (people, 1, 1)))


def _next_day(population: Population, belief: Belief) -> Belief:
    """Predict tomorrow's state before seeing tomorrow's rating."""
    transition = np.array([[population.kept_share, 1.0], [0.0, 1.0]])
    covariance = transition @ belief.covariance @ transition.T
    covariance[:, 0, 0] += population.chance_variance
    return Belief(belief.mean @ transition.T, covariance)


def _correct(
    population: Population, belief: Belief, levels: np.ndarray
) -> tuple[Belief, float]:
    """Correct the prediction for people who rated this day, and only for them."""
    rated = ~np.isnan(levels)
    error = np.where(rated, levels - belief.mean[:, 0], 0.0)
    error_variance = belief.covariance[:, 0, 0] + population.reporting_variance
    gain = belief.covariance[:, :, 0] / error_variance[:, None] * rated[:, None]
    covariance = (
        belief.covariance - gain[:, :, None] * belief.covariance[:, 0, :][:, None, :]
    )
    surprise = 0.5 * (np.log(error_variance) + error**2 / error_variance)
    corrected = Belief(belief.mean + gain * error[:, None], covariance)
    return corrected, float(np.sum(surprise[rated]))


def _make_batches(histories: list[PersonHistory]) -> list[np.ndarray]:
    """Group people with similar lengths. Shorter histories end with empty days."""
    levels = sorted((flare_levels(history) for history in histories), key=len)
    groups = [
        levels[start : start + PEOPLE_PER_BATCH]
        for start in range(0, len(levels), PEOPLE_PER_BATCH)
    ]
    return [
        np.array(
            [
                np.pad(
                    person, (0, len(group[-1]) - len(person)), constant_values=np.nan
                )
                for person in group
            ]
        )
        for group in groups
    ]


def _unpack(parameters: np.ndarray) -> Population:
    """Read the parameters, keeping the share between 0 and 1 and variances positive."""
    kept, irritation, *variances = parameters
    return Population(
        float(expit(kept)), float(irritation), *map(float, np.exp(variances))
    )
