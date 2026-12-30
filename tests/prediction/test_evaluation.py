import numpy as np
import pytest

from prevu.prediction.baselines import LikeTodayForecast
from prevu.prediction.evaluation import (
    ScoredDays,
    error_gain,
    score_on_unseen_people,
)
from tests.histories import make_history, make_people


def _scored(chances: list[float], flares: list[int], started: list[int]) -> ScoredDays:
    people = np.arange(len(chances))
    return ScoredDays(
        np.array(chances), np.array(flares), np.array(started), people, people
    )


SCORED = _scored([0.9, 0.2, 0.8, 0.1], [1, 1, 0, 0], [1, 0, 1, 0])


class RecordingForecast:
    """Remembers who it learned from, and announces 1 if it already knew the person."""

    def fit(self, histories):
        self._known_people = {history.person_id for history in histories}
        return self

    def forecast_every_day(self, history):
        is_known = history.person_id in self._known_people
        return np.full((len(history.logs), 3), float(is_known))


def test_a_perfect_forecast_has_no_error():
    assert _scored([1.0, 0.0], [1, 0], [0, 0]).error() == 0


def test_alerts_are_compared_with_real_flares():
    assert SCORED.flares_announced(alert_level=0.5) == 0.5
    assert SCORED.false_alerts(alert_level=0.5) == 0.5


def test_forecasts_from_calm_days_can_be_scored_alone():
    np.testing.assert_array_equal(SCORED.from_calm_days().chances, [0.2, 0.1])


def test_confidence_table_compares_announced_and_real_shares():
    lowest_group = SCORED.confidence_table(groups=2)[0]

    assert lowest_group == (pytest.approx(0.15), 0.5, 2)


def test_people_are_never_scored_by_a_model_that_learned_from_them():
    scores = score_on_unseen_people(RecordingForecast, make_people())

    assert scores[1].chances.max() == 0


def test_only_days_followed_by_a_rating_are_scored():
    people = [make_history([0, None, 2, 3], f"P{number}") for number in range(5)]

    scores = score_on_unseen_people(LikeTodayForecast, people)

    assert len(scores[1].flares) == 5  # Day 3 to day 4.
    assert len(scores[2].flares) == 5  # Day 1 to day 3.
    assert len(scores[3].flares) == 5  # Day 1 to day 4.


def test_the_gain_is_positive_when_the_error_drops():
    good = _scored([0.9, 0.1], [1, 0], [0, 0])
    bad = _scored([0.5, 0.5], [1, 0], [0, 0])

    gain, low, high = error_gain(good, bad)

    assert low == pytest.approx(gain) == pytest.approx(high) == pytest.approx(0.24)
