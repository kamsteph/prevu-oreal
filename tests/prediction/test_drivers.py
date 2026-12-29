import pytest

from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.prediction.drivers import drivers_ahead


def _history(logs: list[DailyLog]) -> PersonHistory:
    return PersonHistory("P1", usual_cycle_length=28, logs=tuple(logs))


def _log(**changes) -> DailyLog:
    return DailyLog(**({"flare_level": 1, "stress": 3, "sleep_hours": 8} | changes))


def test_the_week_before_the_period_is_seen_in_advance():
    history = _history([_log(cycle_day=20)])

    assert drivers_ahead(history, ("premenstrual",))[0, :, 0].tolist() == [0, 1, 1]


def test_irritation_from_a_new_retinoid_fades():
    logs = [_log()] + [_log(uses_retinoid=True) for _ in range(20)]

    irritation = drivers_ahead(_history(logs), ("new_retinoid",))[:, 0, 0]

    assert irritation[0] == 0
    assert irritation[1] == pytest.approx(1)
    assert irritation[20] < 0.3


def test_not_answering_about_lightening_products_is_accepted():
    history = _history([_log(uses_lightening_product=None)])

    assert drivers_ahead(history, ("lightening",)).sum() == 0
