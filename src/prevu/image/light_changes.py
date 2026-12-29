"""Imitates a different light on a photo, by a known amount."""

import numpy as np

from prevu.image.skin_color import to_linear_light


def change_brightness(photo: np.ndarray, factor: float) -> np.ndarray:
    """Multiply the light: 0.5 is half the light, 2 is twice the light."""
    return _to_photo(to_linear_light(photo) * factor)


def change_warmth(photo: np.ndarray, amount: float) -> np.ndarray:
    """Make the light warmer (above 0, like a lamp) or colder (below 0, like shade)."""
    return _to_photo(to_linear_light(photo) * np.array([1 + amount, 1.0, 1 - amount]))


def _to_photo(light: np.ndarray) -> np.ndarray:
    """Apply the sRGB curve again and round, as a camera would."""
    light = np.clip(light, 0, 1)
    photo = np.where(
        light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055
    )
    return np.round(photo * 255) / 255
