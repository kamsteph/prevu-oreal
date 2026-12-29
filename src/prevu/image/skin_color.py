"""Measures the colour of the skin in a photo, in the CIELAB colour space."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

LONGEST_SIDE = 512
CENTRAL_SHARE = 0.5
# Standard conversion from linear sRGB to CIE XYZ, divided by the D65 white point.
RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
) / np.array([[0.95047], [1.0], [1.08883]])


@dataclass(frozen=True)
class SkinColor:
    """Lightness goes from 0 to 100. Higher redness means redder skin."""

    lightness: float
    redness: float
    yellowness: float


def load_photo(path: Path) -> np.ndarray:
    """Read a photo as red, green and blue values from 0 to 1."""
    with Image.open(path) as image:
        small = image.convert("RGB")
        small.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
        return np.asarray(small, dtype=float) / 255


def measure_skin_color(photo: np.ndarray) -> SkinColor:
    """Take the middle colour of the centre, where the skin normally is."""
    lightness, redness, yellowness = np.median(
        _rgb_to_lab(_central_part(photo)), axis=(0, 1)
    )
    return SkinColor(float(lightness), float(redness), float(yellowness))


def to_linear_light(photo: np.ndarray) -> np.ndarray:
    """Undo the sRGB curve, so values are proportional to real light."""
    return np.where(photo <= 0.04045, photo / 12.92, ((photo + 0.055) / 1.055) ** 2.4)


def _central_part(photo: np.ndarray) -> np.ndarray:
    height, width = photo.shape[:2]
    margin_y = int(height * (1 - CENTRAL_SHARE) / 2)
    margin_x = int(width * (1 - CENTRAL_SHARE) / 2)
    return photo[margin_y : height - margin_y, margin_x : width - margin_x]


def _rgb_to_lab(photo: np.ndarray) -> np.ndarray:
    xyz = to_linear_light(photo) @ RGB_TO_XYZ.T
    curved = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    x, y, z = np.moveaxis(curved, -1, 0)
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)
