from dataclasses import dataclass
from enum import Enum

MAX_AGREED_GAP = 1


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