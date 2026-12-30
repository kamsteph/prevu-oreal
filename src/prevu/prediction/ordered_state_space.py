"""The hybrid model: a hidden skin state with a logistic report of the 0 to 4 level.

    state tomorrow - usual state = kept share x (state today - usual state) + chance
    P(level reaches k)           = logistic(state - step k)

Each person has their own usual state. The model keeps the full probability of
(usual state, state today) on a grid, so it needs no Gaussian approximation.
"""

from typing import Self

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

from prevu.intake.daily_log import FIRST_FLARE_LEVEL, PersonHistory
from prevu.prediction.flares import HORIZONS, flare_levels
from prevu.prediction.state_space import make_batches

STATES = np.linspace(-9, 9, 37)
USUAL_POSITIONS = np.linspace(-2.4, 2.4, 9)
MAX_TRAINING_STEPS = 25
# Share kept, chance, spread between people, then the four steps between levels 0 to 4.
FIRST_GUESS = np.array([1.0, 0.3, 0.7, -1.0, 0.7, 0.7, 0.7])


class OrderedStateSpaceForecast:
    """Follows the hidden state on a grid and rolls it forward."""

    def __init__(self, max_training_steps: int = MAX_TRAINING_STEPS) -> None:
        self._max_training_steps = max_training_steps

    def fit(self, histories: list[PersonHistory]) -> Self:
        """Learn the seven numbers that make the training ratings most likely."""
        batches = make_batches(histories)
        ratings = sum(int(np.sum(~np.isnan(levels))) for levels in batches)

        def surprise(parameters: np.ndarray) -> float:
            self._set_population(parameters)
            return sum(self._filter(levels)[1] for levels in batches) / ratings

        result = minimize(
            surprise,
            FIRST_GUESS,
            method="L-BFGS-B",
            options={"maxiter": self._max_training_steps},
        )
        self._set_population(result.x)
        self.parameters = result.x
        return self

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        beliefs, _ = self._filter(flare_levels(history)[None, :])
        flare_chance = self._level_chances[FIRST_FLARE_LEVEL:].sum(axis=0)
        chances = []
        for belief in beliefs:
            day = []
            for _ in HORIZONS:
                belief = belief @ self._transition
                day.append(float(np.sum(belief * flare_chance)))
            chances.append(day)
        return np.array(chances)

    def _set_population(self, parameters: np.ndarray) -> None:
        kept, chance, spread, first_step, *next_steps = parameters
        usual = np.exp(spread) * USUAL_POSITIONS
        usual_weights = norm.pdf(USUAL_POSITIONS)
        middle = usual[:, None] + expit(kept) * (STATES[None, :] - usual[:, None])
        self._transition = _normalise(
            norm.pdf(STATES[None, None, :], middle[:, :, None], np.exp(chance))
        )
        # The first state is spread as widely as the state spreads in the long run.
        long_run = np.exp(chance) / np.sqrt(1 - expit(kept) ** 2)
        first = _normalise(norm.pdf(STATES[None, :], usual[:, None], long_run))
        self._first_belief = first * (usual_weights / usual_weights.sum())[:, None]
        steps = first_step + np.concatenate([[0.0], np.cumsum(np.exp(next_steps))])
        reached = np.vstack(
            [np.ones_like(STATES), expit(STATES[None, :] - steps[:, None])]
        )
        self._level_chances = reached - np.vstack([reached[1:], np.zeros_like(STATES)])

    def _filter(self, levels: np.ndarray) -> tuple[list[np.ndarray], float]:
        """Read ratings day by day. Beliefs have one row per usual state and person."""
        people = len(levels)
        belief = np.repeat(self._first_belief[:, None, :], people, axis=1)
        beliefs, surprise = [], 0.0
        for day in range(levels.shape[1]):
            if day > 0:
                belief = belief @ self._transition
            rated = np.flatnonzero(~np.isnan(levels[:, day]))
            likelihood = self._level_chances[levels[rated, day].astype(int)]
            seen = belief[:, rated] * likelihood[None]
            evidence = seen.sum(axis=(0, 2))
            belief[:, rated] = seen / evidence[None, :, None]
            surprise -= float(np.log(evidence).sum())
            beliefs.append(belief)
        return beliefs, surprise


def _normalise(chances: np.ndarray) -> np.ndarray:
    return chances / np.maximum(chances.sum(axis=-1, keepdims=True), 1e-300)
