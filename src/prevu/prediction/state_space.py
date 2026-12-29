"""The world model: a Bayesian state-space model of the skin.

Each person has a hidden inflammation, and their own strength for each driver:

    inflammation tomorrow = kept share x inflammation today
                            + usual irritation + (strength x driver) for each driver
                            + chance
    reported flare level  = inflammation + reporting error

A new person starts with the strengths of the average person. Every log then
corrects them, with a Kalman filter, so the model learns what matters to them.
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from prevu.intake.daily_log import FIRST_FLARE_LEVEL, PersonHistory
from prevu.prediction.drivers import DRIVER_NAMES, HORIZONS, drivers_ahead

FLARE_THRESHOLD = FIRST_FLARE_LEVEL - 0.5
FIRST_INFLAMMATION = 1.0
FIRST_INFLAMMATION_VARIANCE = 1.0
MAX_TRAINING_STEPS = 100
TRAINING_PRECISION = 1e-6


@dataclass(frozen=True)
class Population:
    """What the model has learned about people in general."""

    kept_share: float
    strength_means: np.ndarray
    strength_variances: np.ndarray
    chance_variance: float
    reporting_variance: float


@dataclass(frozen=True)
class Belief:
    """What the model thinks after the latest log, one row per person.

    The first value of the state is inflammation. The others are strengths.
    """

    mean: np.ndarray
    covariance: np.ndarray


class StateSpaceForecast:
    """Follows the hidden state of the skin and rolls it forward."""

    def __init__(
        self,
        driver_names: tuple[str, ...] = DRIVER_NAMES,
        max_training_steps: int = MAX_TRAINING_STEPS,
    ) -> None:
        self._driver_names = driver_names
        self._max_training_steps = max_training_steps

    @property
    def strength_names(self) -> tuple[str, ...]:
        return ("usual_irritation", *self._driver_names)

    def fit(self, histories: list[PersonHistory]) -> Self:
        """Learn the population that makes the training logs most likely."""
        groups = _group_by_length(histories)
        batches = [(self._pushes(group), _flare_levels(group)) for group in groups]

        def surprise(parameters: np.ndarray) -> float:
            population = _unpack(parameters)
            return sum(
                _filter_logs(population, pushes, levels)[1]
                for pushes, levels in batches
            ) / len(histories)

        result = minimize(
            surprise,
            _first_guess(len(self.strength_names)),
            method="L-BFGS-B",
            options={"maxiter": self._max_training_steps, "ftol": TRAINING_PRECISION},
        )
        self.population = _unpack(result.x)
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        pushes = self._pushes([history])
        beliefs, _ = _filter_logs(self.population, pushes, _flare_levels([history]))
        chances = [
            self._roll_forward(belief, pushes[:, day])
            for day, belief in enumerate(beliefs)
        ]
        return np.array(chances)

    def personal_strengths(self, history: PersonHistory) -> dict[str, float]:
        """Tell how strongly this person reacts to each driver, as learned so far."""
        beliefs, _ = _filter_logs(
            self.population, self._pushes([history]), _flare_levels([history])
        )
        return dict(zip(self.strength_names, beliefs[-1].mean[0, 1:], strict=True))

    def _roll_forward(self, belief: Belief, pushes: np.ndarray) -> list[float]:
        chances = []
        for column in range(len(HORIZONS)):
            belief = _next_day(self.population, belief, pushes[:, column])
            spread = np.sqrt(
                belief.covariance[0, 0, 0] + self.population.reporting_variance
            )
            chances.append(norm.sf((FLARE_THRESHOLD - belief.mean[0, 0]) / spread))
        return chances

    def _pushes(self, histories: list[PersonHistory]) -> np.ndarray:
        """Give the drivers, with a constant 1 first for the usual irritation."""
        drivers = np.stack([drivers_ahead(h, self._driver_names) for h in histories])
        return np.concatenate([np.ones((*drivers.shape[:-1], 1)), drivers], axis=-1)


def _filter_logs(
    population: Population, pushes: np.ndarray, levels: np.ndarray
) -> tuple[list[Belief], float]:
    """Read the logs day by day. Return each day's belief and the total surprise."""
    belief = _first_belief(population, people=len(levels))
    beliefs, surprise = [], 0.0
    for day in range(levels.shape[1]):
        if day > 0:
            belief = _next_day(population, belief, pushes[:, day - 1, 0])
        belief, day_surprise = _correct(population, belief, levels[:, day])
        beliefs.append(belief)
        surprise += day_surprise
    return beliefs, surprise


def _first_belief(population: Population, people: int) -> Belief:
    mean = np.concatenate([[FIRST_INFLAMMATION], population.strength_means])
    variances = np.concatenate(
        [[FIRST_INFLAMMATION_VARIANCE], population.strength_variances]
    )
    return Belief(
        np.tile(mean, (people, 1)), np.tile(np.diag(variances), (people, 1, 1))
    )


def _next_day(population: Population, belief: Belief, pushes: np.ndarray) -> Belief:
    """Predict tomorrow's state before seeing tomorrow's log."""
    people, size = belief.mean.shape
    transition = np.tile(np.eye(size), (people, 1, 1))
    transition[:, 0, 0] = population.kept_share
    transition[:, 0, 1:] = pushes
    mean = np.einsum("pij,pj->pi", transition, belief.mean)
    covariance = transition @ belief.covariance @ transition.transpose(0, 2, 1)
    covariance[:, 0, 0] += population.chance_variance
    return Belief(mean, covariance)


def _correct(
    population: Population, belief: Belief, levels: np.ndarray
) -> tuple[Belief, float]:
    """Correct the prediction with the level that was really reported."""
    error = levels - belief.mean[:, 0]
    error_variance = belief.covariance[:, 0, 0] + population.reporting_variance
    gain = belief.covariance[:, :, 0] / error_variance[:, None]
    mean = belief.mean + gain * error[:, None]
    covariance = (
        belief.covariance - gain[:, :, None] * belief.covariance[:, 0, :][:, None, :]
    )
    surprise = 0.5 * np.sum(np.log(error_variance) + error**2 / error_variance)
    return Belief(mean, covariance), float(surprise)


def _group_by_length(histories: list[PersonHistory]) -> list[list[PersonHistory]]:
    lengths = sorted({len(history.logs) for history in histories})
    return [[h for h in histories if len(h.logs) == length] for length in lengths]


def _flare_levels(histories: list[PersonHistory]) -> np.ndarray:
    return np.array(
        [[log.flare_level for log in h.logs] for h in histories], dtype=float
    )


def _first_guess(strengths: int) -> np.ndarray:
    return np.concatenate(
        [[1.0], np.full(strengths, 0.1), np.full(strengths, -4.0), [-2.0, -2.0]]
    )


def _unpack(parameters: np.ndarray) -> Population:
    """Read the parameters, keeping shares between 0 and 1 and variances positive."""
    strengths = (len(parameters) - 3) // 2
    return Population(
        kept_share=float(expit(parameters[0])),
        strength_means=parameters[1 : 1 + strengths],
        strength_variances=np.exp(parameters[1 + strengths : 1 + 2 * strengths]),
        chance_variance=float(np.exp(parameters[-2])),
        reporting_variance=float(np.exp(parameters[-1])),
    )
