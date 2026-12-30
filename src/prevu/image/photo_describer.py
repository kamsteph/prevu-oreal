"""Turns photos into numbers with DINOv2, which stays fixed: we never train it.

DINOv2 comes from Meta, under the Apache 2.0 licence. This module needs PyTorch, which
Kaggle already has. The rest of the project works without it.
"""

from collections.abc import Iterable, Iterator
from itertools import islice

import numpy as np
import torch
from torch.nn.functional import interpolate, normalize

DINOV2_REPOSITORY = "facebookresearch/dinov2"
DINOV2_MODEL = "dinov2_vitb14"
PHOTO_SIDE = 224
PHOTOS_AT_ONCE = 32
# The usual colour scale of the images DINOv2 learned from.
COLOR_MEAN = (0.485, 0.456, 0.406)
COLOR_SPREAD = (0.229, 0.224, 0.225)


class PhotoDescriber:
    """Gives 768 numbers per photo. Similar photos get similar numbers."""

    def __init__(self) -> None:
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = torch.hub.load(DINOV2_REPOSITORY, DINOV2_MODEL)
        self._model.eval().to(self._device)

    def describe(self, photos: Iterable[np.ndarray]) -> np.ndarray:
        """Describe each photo with a list of numbers of length 1."""
        described = []
        with torch.inference_mode():
            for group in _split_in_groups(photos):
                pixels = torch.stack([prepare_photo(photo) for photo in group])
                numbers = self._model(pixels.to(self._device))
                described.append(normalize(numbers).cpu().numpy())
        return np.concatenate(described)


def prepare_photo(photo: np.ndarray) -> torch.Tensor:
    """Keep the central square, resize it, and use the colour scale DINOv2 expects."""
    height, width = photo.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    square = photo[top : top + side, left : left + side]
    pixels = torch.from_numpy(square.copy()).float().permute(2, 0, 1)[None]
    small = interpolate(
        pixels, size=(PHOTO_SIDE, PHOTO_SIDE), mode="bicubic", antialias=True
    )[0].clamp(0, 1)
    mean = torch.tensor(COLOR_MEAN)[:, None, None]
    spread = torch.tensor(COLOR_SPREAD)[:, None, None]
    return (small - mean) / spread


def _split_in_groups(photos: Iterable[np.ndarray]) -> Iterator[list[np.ndarray]]:
    """Load a few photos at a time, so memory stays small."""
    remaining = iter(photos)
    while group := list(islice(remaining, PHOTOS_AT_ONCE)):
        yield group
