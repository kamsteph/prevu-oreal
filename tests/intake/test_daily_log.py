import pytest

from prevu.intake.daily_log import DailyLog


@pytest.mark.parametrize(
    "wrong_value",
    [{"flare_level": 4}, {"stress": 0}, {"sleep_hours": 25}, {"cycle_day": 0}],
)
def test_impossible_values_are_refused(wrong_value):
    valid_log = {"flare_level": 1, "stress": 3, "sleep_hours": 7}

    with pytest.raises(ValueError):
        DailyLog(**(valid_log | wrong_value))


def test_a_flare_starts_at_level_two():
    assert not DailyLog(flare_level=1, stress=3, sleep_hours=7).is_flare
    assert DailyLog(flare_level=2, stress=3, sleep_hours=7).is_flare
