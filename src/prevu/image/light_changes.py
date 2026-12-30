"""Changes a photo by a known amount: its light, or the redness of its centre."""

import numpy as np

from prevu.image.skin_color import to_linear_light

PATCH_RADIUS = 0.25
PATCH_EDGE = 0.05


def change_brightness(photo: np.ndarray, factor: float) -> np.ndarray:
    """Multiply the light: 0.5 is half the light, 2 is twice the light."""
    return _to_photo(to_linear_light(photo) * factor)


def change_warmth(photo: np.ndarray, amount: float) -> np.ndarray:
    """Make the light warmer (above 0, like a lamp) or colder (below 0, like shade)."""
    return _to_photo(to_linear_light(photo) * np.array([1 + amount, 1.0, 1 - amount]))


def redden_centre(photo: np.ndarray, amount: float) -> np.ndarray:
    """Make a round patch in the centre redder, as a flare would, with a soft edge."""
    patch = _central_patch(*photo.shape[:2])[..., None]
    kept_color = 1 - amount * patch * np.array([0.0, 1.0, 1.0])
    return _to_photo(to_linear_light(photo) * kept_color)


def _central_patch(height: int, width: int) -> np.ndarray:
    """Give 1 inside the patch and 0 outside, sized by the photo's short side."""
    rows, columns = np.ogrid[:height, :width]
    distance = np.hypot(rows - (height - 1) / 2, columns - (width - 1) / 2)
    distance = distance / min(height, width)
    return np.clip((PATCH_RADIUS - distance) / PATCH_EDGE + 0.5, 0, 1)


def _to_photo(light: np.ndarray) -> np.ndarray:
    """Apply the sRGB curve again and round, as a camera would."""
    light = np.clip(light, 0, 1)
    photo = np.where(
        light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055
    )
    return np.round(photo * 255) / 255
