import pytest

from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.safety import rules
from prevu.safety.rules import Priority, WarningSign, choose_message

HIGH_CHANCES = [0.3, 0.5, 0.72]


def _history(days: int = 30, **changes) -> PersonHistory:
    log = DailyLog(**({"flare_level": 1, "stress": 3, "sleep_hours": 7} | changes))
    return PersonHistory("P1", logs=(log,) * days)


@pytest.mark.parametrize("sign", WarningSign)
def test_every_warning_sign_blocks_the_forecast(sign):
    message = choose_message(HIGH_CHANCES, _history(), frozenset({sign}))

    assert message.priority != Priority.FORECAST
    assert "in 10" not in message.text


def test_the_most_serious_sign_wins():
    signs = frozenset(
        {WarningSign.BURNING, WarningSign.FEVER, WarningSign.TROUBLE_BREATHING}
    )

    message = choose_message(HIGH_CHANCES, _history(), signs)

    assert message.priority == Priority.EMERGENCY


def test_a_past_lightening_product_still_changes_the_advice():
    using = _history(days=1, uses_lightening_product=True)
    stopped = _history(days=20)
    history = PersonHistory("P1", using.logs + stopped.logs)

    message = choose_message(HIGH_CHANCES, history, frozenset({WarningSign.BURNING}))

    assert message.text == rules.LIGHTENING_PRODUCT_TEXT


def test_the_forecast_gives_the_day_and_the_chance():
    message = choose_message(HIGH_CHANCES, _history())

    assert message.text == "A flare is likely in 3 days: about 7 in 10."


@pytest.mark.parametrize(
    ("chance", "expected"), [(0.0, "about 1 in 10"), (1.0, "about 9 in 10")]
)
def test_the_forecast_never_sounds_certain(chance, expected):
    assert expected in choose_message([chance] * 3, _history()).text


def test_a_new_user_is_told_the_estimate_is_early():
    assert "early estimate" in choose_message(HIGH_CHANCES, _history(days=13)).text
    assert "early estimate" not in choose_message(HIGH_CHANCES, _history(days=14)).text


def test_missed_days_do_not_count_as_learning():
    history = PersonHistory("P1", _history(days=13).logs + (DailyLog(),) * 5)
    tonight = PersonHistory("P1", history.logs[13:] + history.logs[:13])

    assert "early estimate" in choose_message(HIGH_CHANCES, tonight).text


def test_the_pharmacist_is_suggested_once_when_a_lightening_product_starts():
    first_day = _history(days=1, uses_lightening_product=True)
    second_day = _history(days=2, uses_lightening_product=True)

    assert rules.FIRST_USE_TEXT in choose_message(HIGH_CHANCES, first_day).text
    assert rules.FIRST_USE_TEXT not in choose_message(HIGH_CHANCES, second_day).text


@pytest.mark.parametrize(
    "name", [name for name in dir(rules) if name.endswith("_TEXT")]
)
def test_no_message_names_a_disease_or_gives_a_treatment_order(name):
    text = getattr(rules, name).lower()

    for forbidden in (
        "acne",
        "eczema",
        "rosacea",
        "melasma",
        "infection",
        "stop using",
    ):
        assert forbidden not in text


@pytest.mark.parametrize(
    ("chances", "expected"),
    [
        ([0.9, 0.8, 0.7], "likely to still be there in 3 days: about 7 in 10"),
        ([0.8, 0.5, 0.3], "likely to still be there tomorrow: about 8 in 10"),
        ([0.5, 0.4, 0.3], "may be easing: about 5 in 10"),
    ],
)
def test_a_person_in_a_flare_reads_how_long_it_could_stay(chances, expected):
    message = choose_message(chances, _history(flare_level=2))

    assert expected in message.text
