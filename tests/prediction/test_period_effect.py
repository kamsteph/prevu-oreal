import pytest

from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.prediction.period_effect import measure_period_effect

CYCLE = 28


def _history(flares_before_period: bool, cycles: int = 3) -> PersonHistory:
    """Periods start on days 0, 28, 56... and last three days."""
    return PersonHistory(
        "P1",
        tuple(
            DailyLog(
                flare_level=3 if flares_before_period and day % CYCLE >= 21 else 0,
                has_period=day % CYCLE < 3,
            )
            for day in range(cycles * CYCLE + 1)
        ),
    )


def test_flares_before_each_period_are_found():
    effect = measure_period_effect([_history(True)] * 4)

    assert (effect.people, effect.change) == (4, 1.0)


def test_no_change_is_reported_as_zero():
    assert measure_period_effect([_history(False)]).change == 0


def test_people_without_periods_cannot_be_compared():
    history = PersonHistory("P1", (DailyLog(flare_level=1),) * 60)

    with pytest.raises(ValueError):
        measure_period_effect([history])
