"""Invented numbers with a known answer. They check the method, never the skin."""

import numpy as np
import pytest

from prevu.image import tone_test
from prevu.image.described_cases import DescribedCases
from prevu.image.light_memory_test import compare
from prevu.image.tone_test import measure_learning_curve, score_chances

SIZE = 6


def _make_cases(band: str, count: int, clue: int, seed: int) -> DescribedCases:
    """Hide the answer in one column, the clue, which can differ between tones."""
    random = np.random.default_rng(seed)
    is_eczema = random.random(count) < 0.5
    numbers = random.normal(size=(count, SIZE))
    numbers[:, clue] += 3 * is_eczema
    return DescribedCases(
        numbers, is_eczema, np.full(count, band), np.arange(count) % 5 + 1
    )


@pytest.fixture(autouse=True)
def quick_settings(monkeypatch):
    monkeypatch.setattr(tone_test, "ADDED_CASES", (0, 80))
    monkeypatch.setattr(tone_test, "DRAWS", 3)
    monkeypatch.setattr(tone_test, "RESAMPLINGS", 50)


def test_new_tone_cases_help_when_the_new_tone_is_different():
    light = _make_cases("light", 300, clue=0, seed=1)
    medium = _make_cases("medium", 150, clue=1, seed=2)

    before, after = measure_learning_curve(light, medium)

    assert before.with_medium.value < 0.65
    assert after.with_medium.value > 0.75
    assert after.with_light.value < 0.65


def test_new_tone_cases_bring_nothing_when_both_tones_are_alike():
    light = _make_cases("light", 300, clue=0, seed=1)
    medium = _make_cases("medium", 150, clue=0, seed=2)

    before, after = measure_learning_curve(light, medium)

    assert before.with_medium.value > 0.9
    assert after.with_medium.value - after.with_light.value < 0.03


def test_few_cases_give_a_wide_margin():
    many = _make_cases("light", 400, clue=0, seed=3)
    few = many.keep(np.arange(20))
    noise = np.random.default_rng(4).normal(size=400)

    wide = score_chances(few, [few.numbers[:, 0] + noise[:20]])
    narrow = score_chances(many, [many.numbers[:, 0] + noise])

    assert wide.high - wide.low > 2 * (narrow.high - narrow.low)


def test_a_photo_is_recognised_when_its_own_original_is_the_closest():
    originals = np.eye(3)
    changed = np.array([[0.9, 0.1, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])

    similarity, recognised = compare(originals, changed)

    np.testing.assert_allclose(similarity, [0.9, 0.6, 1.0])
    np.testing.assert_array_equal(recognised, [True, False, True])
