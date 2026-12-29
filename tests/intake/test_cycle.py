from prevu.intake.cycle import expected_cycle_day, is_premenstrual


def test_only_the_last_week_of_the_cycle_is_premenstrual():
    assert not is_premenstrual(21, 28)
    assert is_premenstrual(22, 28)
    assert is_premenstrual(28, 28)


def test_people_without_a_cycle_are_never_premenstrual():
    assert not is_premenstrual(None, None)
    assert expected_cycle_day(None, None, days_ahead=3) is None


def test_a_new_cycle_starts_after_the_last_day():
    assert expected_cycle_day(27, 28, days_ahead=1) == 28
    assert expected_cycle_day(27, 28, days_ahead=3) == 2


def test_a_late_period_is_expected_tomorrow():
    assert expected_cycle_day(31, 28, days_ahead=1) == 1
