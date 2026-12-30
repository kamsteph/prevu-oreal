import numpy as np
import pytest

from prevu.image.photo_check import PhotoAdvice
from prevu.image.skin_color import SkinColor
from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.pipeline import EveningEntry, EveningPipeline
from prevu.prediction.logistic_forecast import LogisticForecast
from prevu.prediction.state_space import StateSpaceForecast
from prevu.safety.rules import Priority, WarningSign
from tests.histories import make_people

TONIGHT = DailyLog(flare_level=1, stress=4, sleep_hours=6)
FIRST_PHOTO = SkinColor(lightness=60, redness=15, yellowness=18)
WARM_PHOTO = SkinColor(lightness=60, redness=19, yellowness=26)
NEW_PERSON = PersonHistory("P1", logs=())


class FixedForecast:
    """Announces the number of logs it received, to show what it was given."""

    def forecast_every_day(self, history: PersonHistory) -> np.ndarray:
        return np.array([[0.1, 0.2, 0.1 * len(h)] for h in _growing(history.logs)])


def _growing(logs: tuple[DailyLog, ...]) -> list[tuple[DailyLog, ...]]:
    return [logs[: day + 1] for day in range(len(logs))]


@pytest.fixture
def pipeline() -> EveningPipeline:
    return EveningPipeline(FixedForecast())


def test_the_forecast_includes_tonight(pipeline):
    history = PersonHistory("P1", logs=(TONIGHT,) * 6)

    result = pipeline.run(history, EveningEntry(TONIGHT))

    assert "in 3 days: about 7 in 10" in result.message.text
    assert len(result.history.logs) == 7
    assert len(history.logs) == 6


def test_a_warning_sign_hides_the_forecast_and_the_photo_advice(pipeline):
    entry = EveningEntry(
        TONIGHT, frozenset({WarningSign.SWOLLEN_EYES_OR_LIPS}), WARM_PHOTO
    )

    result = pipeline.run(NEW_PERSON, entry, FIRST_PHOTO)

    assert result.message.priority == Priority.EMERGENCY
    assert result.photo_advice is None


def test_a_photo_gets_advice_but_never_changes_the_message(pipeline):
    without_photo = pipeline.run(NEW_PERSON, EveningEntry(TONIGHT), FIRST_PHOTO)
    with_photo = pipeline.run(
        NEW_PERSON, EveningEntry(TONIGHT, photo=WARM_PHOTO), FIRST_PHOTO
    )

    assert with_photo.photo_advice == PhotoAdvice.TOO_WARM
    assert with_photo.message == without_photo.message


def test_the_first_photo_has_nothing_to_be_compared_with(pipeline):
    result = pipeline.run(NEW_PERSON, EveningEntry(TONIGHT, photo=FIRST_PHOTO))

    assert result.photo_advice is None


@pytest.mark.parametrize("make_forecast", [LogisticForecast, StateSpaceForecast])
def test_a_real_forecast_works_from_the_first_evening(make_forecast):
    pipeline = EveningPipeline(make_forecast().fit(make_people()))

    result = pipeline.run(NEW_PERSON, EveningEntry(TONIGHT))

    assert result.message.priority == Priority.FORECAST
    assert "early estimate" in result.message.text
