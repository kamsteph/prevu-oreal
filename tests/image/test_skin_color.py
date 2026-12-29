import numpy as np
import pytest

from prevu.image.light_changes import change_brightness, change_warmth
from prevu.image.skin_color import measure_skin_color

SKIN = (0.80, 0.60, 0.50)
RED_SKIN = (0.85, 0.50, 0.45)


def _photo(color: tuple[float, float, float]) -> np.ndarray:
    return np.tile(np.array(color), (40, 40, 1))


def test_known_colors_match_the_cielab_standard():
    white = measure_skin_color(_photo((1, 1, 1)))
    red = measure_skin_color(_photo((1, 0, 0)))

    assert (white.lightness, white.redness) == pytest.approx((100, 0), abs=0.1)
    assert (red.lightness, red.redness, red.yellowness) == pytest.approx(
        (53.2, 80.1, 67.2), abs=0.2
    )


def test_redder_skin_has_a_higher_redness():
    assert (
        measure_skin_color(_photo(RED_SKIN)).redness
        > measure_skin_color(_photo(SKIN)).redness
    )


def test_the_edges_of_the_photo_are_ignored():
    photo = _photo(SKIN)
    photo[:8] = photo[:, :8] = 0

    assert measure_skin_color(photo) == measure_skin_color(_photo(SKIN))


def test_less_light_makes_the_photo_darker():
    darker = measure_skin_color(change_brightness(_photo(SKIN), 0.5))

    assert darker.lightness < measure_skin_color(_photo(SKIN)).lightness


def test_warmer_light_makes_the_same_skin_look_redder():
    warmer = measure_skin_color(change_warmth(_photo(SKIN), 0.1))
    original = measure_skin_color(_photo(SKIN))

    assert warmer.redness > original.redness
    assert warmer.yellowness > original.yellowness


def test_no_change_keeps_the_photo():
    np.testing.assert_allclose(
        change_brightness(_photo(SKIN), 1), _photo(SKIN), atol=0.01
    )
