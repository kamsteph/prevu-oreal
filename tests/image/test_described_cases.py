import numpy as np
from PIL import Image

from prevu.dataset.skin_labels import LabelledCase
from prevu.image.described_cases import describe_cases, describe_first_photos
from prevu.image.light_changes import change_brightness


def _describe_by_average_color(photos):
    return np.array([photo.mean(axis=(0, 1)) for photo in photos])


def _save_photo(folder, name, value):
    Image.new("RGB", (8, 8), (value, value, value)).save(folder / name)


def _case(case_id, *photos):
    return LabelledCase(case_id, "light", 1, True, photos)


def test_photos_of_one_case_are_averaged(tmp_path):
    _save_photo(tmp_path, "a.png", 0)
    _save_photo(tmp_path, "b.png", 255)
    cases = [_case("missing", "c.png"), _case("two", "x/a.png", "x/b.png")]

    described = describe_cases(cases, tmp_path, _describe_by_average_color)

    np.testing.assert_allclose(described.numbers, [[0.5, 0.5, 0.5]])


def test_each_light_change_is_described_again(tmp_path):
    _save_photo(tmp_path, "a.png", 200)

    originals, changed = describe_first_photos(
        [_case("one", "a.png")],
        tmp_path,
        _describe_by_average_color,
        {"half": (change_brightness, 0.5)},
    )

    assert changed["half"].shape == originals.numbers.shape
    assert changed["half"].max() < originals.numbers.min()
