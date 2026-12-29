from dataclasses import dataclass
from enum import Enum

MAX_AGREED_GAP = 2

FIRST_MEDIUM_TONE = 3.5
FIRST_DARK_TONE = 6.5

class ToneBand(Enum):
    LIGHT = "light"
    MEDIUM = "medium"
    DARK = "dark"


def find_tone_band(tone: float) -> ToneBand:
    """Place a tone in the light, medium or dark band."""
    if tone < FIRST_MEDIUM_TONE:
        return ToneBand.LIGHT
    if tone < FIRST_DARK_TONE:
        return ToneBand.MEDIUM
    return ToneBand.DARK

class Reliability(Enum):
    AGREED = "agreed"
    SINGLE_RATER = "single_rater"
    DISPUTED = "disputed"
    UNKNOWN = "unknown"

@dataclass(frozen=True)
class SkinToneEstimate:
    tone: float | None
    reliability: Reliability

def resolve_skin_tone(
        india_rating: int | None,
        us_rating: int | None,
) -> SkinToneEstimate:
    """Resolve two ratings into one final tone."""
    if india_rating is None and us_rating is None:
        return SkinToneEstimate(None, Reliability.UNKNOWN)

    if india_rating is None or us_rating is None:
        only_rating = india_rating if india_rating is not None else us_rating
        return SkinToneEstimate(only_rating, Reliability.SINGLE_RATER)

    gap = abs(india_rating - us_rating)
    if gap > MAX_AGREED_GAP:
        return SkinToneEstimate(None, Reliability.DISPUTED)

    return SkinToneEstimate((india_rating + us_rating) / 2, Reliability.AGREED)