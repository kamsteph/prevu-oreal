"""Decides what the person is allowed to read. Warning signs always block the forecast.

These rules follow public guidance from the American Academy of Dermatology and the
National Eczema Society. A pharmacist or doctor must review them before real use.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from prevu.intake.daily_log import PersonHistory

EARLY_ESTIMATE_DAYS = 14
POSSIBLE_FLARE = 0.4
LIKELY_FLARE = 0.6


class WarningSign(Enum):
    TROUBLE_BREATHING = "trouble breathing"
    TROUBLE_SWALLOWING = "trouble swallowing"
    SWOLLEN_EYES_OR_LIPS = "swollen eyes or lips"
    FEVER = "fever or feeling ill"
    SPREADS_FAST = "spreads quickly"
    PAINFUL = "painful"
    BLISTERS_OR_SORES = "blisters, open sores or raw skin"
    MOST_OF_BODY = "covers most of the body"
    EYES_MOUTH_OR_GENITALS = "on the eyes, lips, mouth or genitals"
    PUS_OR_CRUSTS = "pus, yellow crusts or a bad smell"
    THINNING = "skin getting thinner"
    BURNING = "burning"
    NEW_DARKENING = "new darkening"


EMERGENCY_SIGNS = frozenset(
    {
        WarningSign.TROUBLE_BREATHING,
        WarningSign.TROUBLE_SWALLOWING,
        WarningSign.SWOLLEN_EYES_OR_LIPS,
    }
)
PRODUCT_SIGNS = frozenset(
    {WarningSign.THINNING, WarningSign.BURNING, WarningSign.NEW_DARKENING}
)

EMERGENCY_TEXT = (
    "Get emergency help now. What you describe can be serious. "
    "Call your local emergency number."
)
MEDICAL_CARE_TEXT = (
    "Please get medical care today. PRÉVU cannot assess what you describe, "
    "so it is not showing a forecast."
)
LIGHTENING_PRODUCT_TEXT = (
    "Please show your lightening product to a pharmacist or doctor, today if you can. "
    "Some of these products contain harmful ingredients, and others can cause a reaction "
    "when they are stopped suddenly. They can tell you what to do with yours."
)
PHARMACIST_TEXT = (
    "Please ask a pharmacist or doctor about this change in your skin, "
    "and show them the products you use."
)
FIRST_USE_TEXT = (
    "You reported a lightening product for the first time. "
    "A pharmacist can check what is in it."
)


class Priority(Enum):
    EMERGENCY = "emergency"
    MEDICAL_CARE = "medical care"
    PROFESSIONAL_ADVICE = "professional advice"
    FORECAST = "forecast"


@dataclass(frozen=True)
class Message:
    priority: Priority
    text: str


def choose_message(
    chances: Sequence[float],
    history: PersonHistory,
    warning_signs: frozenset[WarningSign] = frozenset(),
) -> Message:
    """Choose the one message to show. The most serious rule wins."""
    if warning_signs & EMERGENCY_SIGNS:
        return Message(Priority.EMERGENCY, EMERGENCY_TEXT)
    if warning_signs - PRODUCT_SIGNS:
        return Message(Priority.MEDICAL_CARE, MEDICAL_CARE_TEXT)
    if warning_signs:
        used_lightening = any(log.uses_lightening_product for log in history.logs)
        text = LIGHTENING_PRODUCT_TEXT if used_lightening else PHARMACIST_TEXT
        return Message(Priority.PROFESSIONAL_ADVICE, text)

    sentences = [_describe_forecast(chances)]
    if len(history.logs) < EARLY_ESTIMATE_DAYS:
        sentences.append(
            "This is an early estimate: PRÉVU is still learning your skin."
        )
    if _is_first_lightening_use(history):
        sentences.append(FIRST_USE_TEXT)
    return Message(Priority.FORECAST, " ".join(sentences))


def _describe_forecast(chances: Sequence[float]) -> str:
    highest = max(chances)
    days_ahead = list(chances).index(highest) + 1
    when = "tomorrow" if days_ahead == 1 else f"in {days_ahead} days"
    # Never announce certainty, in either direction.
    out_of_ten = min(9, max(1, round(highest * 10)))
    if highest >= LIKELY_FLARE:
        return f"A flare is likely {when}: about {out_of_ten} in 10."
    if highest >= POSSIBLE_FLARE:
        return f"A flare is possible {when}: about {out_of_ten} in 10."
    return (
        f"No flare is expected in the next {len(chances)} days, "
        f"but it can still happen: about {out_of_ten} in 10."
    )


def _is_first_lightening_use(history: PersonHistory) -> bool:
    *earlier, today = history.logs
    return bool(today.uses_lightening_product) and not any(
        log.uses_lightening_product for log in earlier
    )
