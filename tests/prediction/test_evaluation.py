import numpy as np
import pytest

from prevu.prediction.evaluation import ScoredDays

SCORED = ScoredDays(
    chances=np.array([0.9, 0.2, 0.8, 0.1]), flares=np.array([1, 1, 0, 0])
)


def test_a_perfect_forecast_has_no_error():
    perfect = ScoredDays(chances=np.array([1.0, 0.0]), flares=np.array([1, 0]))

    assert perfect.error() == 0


def test_alerts_are_compared_with_real_flares():
    assert SCORED.flares_announced(alert_level=0.5) == 0.5
    assert SCORED.false_alerts(alert_level=0.5) == 0.5


def test_confidence_table_compares_announced_and_real_shares():
    lowest_group = SCORED.confidence_table(groups=2)[0]

    assert lowest_group == (pytest.approx(0.15), 0.5, 2)
