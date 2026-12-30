"""Runs one evening: a daily log goes in, one safe message comes out.

A photo never changes the forecast. On real SCIN photos, about half of the pairs that
passed the photo check still looked visibly redder or calmer, so a photo is only
kept as a visual record. The forecast relies on the flare level the person reports.
"""

from dataclasses import dataclass, replace

from prevu.image.photo_check import PhotoAdvice, check_photo
from prevu.image.skin_color import SkinColor
from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.prediction.evaluation import Forecast
from prevu.safety.rules import Message, Priority, WarningSign, choose_message


@dataclass(frozen=True)
class EveningEntry:
    """Everything one person sends in one evening."""

    log: DailyLog
    warning_signs: frozenset[WarningSign] = frozenset()
    photo: SkinColor | None = None


@dataclass(frozen=True)
class EveningResult:
    """What to show, and the history to keep for tomorrow."""

    history: PersonHistory
    message: Message
    photo_advice: PhotoAdvice | None


class EveningPipeline:
    """Joins the log, the forecast, the safety rules and the photo check."""

    def __init__(self, forecast: Forecast) -> None:
        self._forecast = forecast

    def run(
        self,
        history: PersonHistory,
        entry: EveningEntry,
        first_photo: SkinColor | None = None,
    ) -> EveningResult:
        updated = replace(history, logs=(*history.logs, entry.log))
        chances = self._forecast.forecast_every_day(updated)[-1]
        message = choose_message(chances, updated, entry.warning_signs)
        return EveningResult(
            updated, message, _advise_on_photo(message, first_photo, entry.photo)
        )


def _advise_on_photo(
    message: Message, first_photo: SkinColor | None, photo: SkinColor | None
) -> PhotoAdvice | None:
    """Stay silent about the photo when the person needs help first."""
    if message.priority != Priority.FORECAST or first_photo is None or photo is None:
        return None
    return check_photo(first_photo, photo)
