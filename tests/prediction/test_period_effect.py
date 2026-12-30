import numpy as np
import pytest

from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.prediction.period_effect import describe_cycle, measure_period_effect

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


def test_the_cycle_is_unknown_without_a_period():
    history = PersonHistory("P1", (DailyLog(flare_level=1),) * 5)

    assert all(column.sum() == 0 for column in describe_cycle(history, horizon=3))


def test_the_week_before_the_next_period_is_expected():
    _, cycle_known, before_period = describe_cycle(_history(True, cycles=1), horizon=3)

    assert cycle_known.all()
    # Three days ahead of days 18 to 24 are days 21 to 27 of a 28-day cycle.
    assert np.flatnonzero(before_period).tolist() == [18, 19, 20, 21, 22, 23, 24]


def test_the_cycle_never_uses_later_periods():
    logs = _history(True, cycles=2).logs
    known = PersonHistory("P1", logs[:20])

    full = describe_cycle(PersonHistory("P1", logs), horizon=1)
    partial = describe_cycle(known, horizon=1)

    for all_days, known_days in zip(full, partial, strict=True):
        np.testing.assert_array_equal(all_days[:20], known_days)
