"""Decides whether a new photo can be compared with the person's first photo.

The limits come from the light test on 546 SCIN photos of light and medium skin.
Up to them, at most 5% of photos looked visibly redder or calmer, when only the
brightness or only the warmth changed. They have not been tested on dark skin.

Real photos are harder: among pairs that passed, 48% still looked visibly redder or
calmer, against 66% of refused pairs. An accepted photo is not a measure of the skin.
"""

from enum import Enum

from prevu.image.skin_color import SkinColor

MAX_LIGHTNESS_CHANGE = 5.0
MAX_YELLOWNESS_CHANGE = 2.0


class PhotoAdvice(Enum):
    """What to tell the person about the new photo."""

    ACCEPTED = (
        "The light is close to your first photo. "
        "Small differences in colour can still come from the light or the angle."
    )
    TOO_WARM = (
        "The light is more yellow than in your first photo. "
        "Turn off nearby lamps, use daylight, and take the photo again."
    )
    TOO_COLD = (
        "The light is bluer than in your first photo. "
        "Move away from shade or screens, and take the photo again."
    )
    TOO_DARK = (
        "This photo is darker than your first one. "
        "Move closer to a window, and take it again."
    )
    TOO_BRIGHT = (
        "This photo is brighter than your first one. "
        "Avoid flash and direct sun, and take it again."
    )


def check_photo(first: SkinColor, new: SkinColor) -> PhotoAdvice:
    """Compare the light of two photos. Colour comes first: it misleads the most."""
    yellowness_change = new.yellowness - first.yellowness
    if yellowness_change > MAX_YELLOWNESS_CHANGE:
        return PhotoAdvice.TOO_WARM
    if yellowness_change < -MAX_YELLOWNESS_CHANGE:
        return PhotoAdvice.TOO_COLD

    lightness_change = new.lightness - first.lightness
    if lightness_change < -MAX_LIGHTNESS_CHANGE:
        return PhotoAdvice.TOO_DARK
    if lightness_change > MAX_LIGHTNESS_CHANGE:
        return PhotoAdvice.TOO_BRIGHT
    return PhotoAdvice.ACCEPTED
