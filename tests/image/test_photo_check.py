import pytest

from prevu.image.photo_check import PhotoAdvice, check_photo
from prevu.image.skin_color import SkinColor

FIRST_PHOTO = SkinColor(lightness=60, redness=15, yellowness=18)


@pytest.mark.parametrize(
    ("lightness", "yellowness", "expected"),
    [
        (60, 18, PhotoAdvice.ACCEPTED),
        (55, 20, PhotoAdvice.ACCEPTED),
        (54, 18, PhotoAdvice.TOO_DARK),
        (66, 18, PhotoAdvice.TOO_BRIGHT),
        (60, 21, PhotoAdvice.TOO_WARM),
        (60, 15, PhotoAdvice.TOO_COLD),
    ],
)
def test_photos_in_a_different_light_are_refused(lightness, yellowness, expected):
    new_photo = SkinColor(lightness, redness=15, yellowness=yellowness)

    assert check_photo(FIRST_PHOTO, new_photo) == expected


def test_a_real_flare_in_the_same_light_is_accepted():
    flare = SkinColor(lightness=58, redness=25, yellowness=18)

    assert check_photo(FIRST_PHOTO, flare) == PhotoAdvice.ACCEPTED


def test_the_color_of_the_light_is_corrected_first():
    dark_and_warm = SkinColor(lightness=40, redness=15, yellowness=25)

    assert check_photo(FIRST_PHOTO, dark_and_warm) == PhotoAdvice.TOO_WARM
