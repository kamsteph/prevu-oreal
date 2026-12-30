"""Question 4b: does DINOv2 describe the same skin the same way when the light changes?

Three checks, for each change of light:
- Similarity: how close the new description is to the original one (1 is identical).
- Recognised: does the changed photo still look most like its own original?
- Answer changed: does the eczema classifier give the opposite answer?
"""

from collections.abc import Callable

import numpy as np

from prevu.image.described_cases import DescribedCases
from prevu.image.light_changes import (
    change_brightness,
    change_warmth,
    redden_centre,
)
from prevu.image.tone_test import train

LIGHT_CHANGES: dict[str, tuple[Callable, float]] = {
    "40% darker": (change_brightness, 0.6),
    "20% darker": (change_brightness, 0.8),
    "20% brighter": (change_brightness, 1.2),
    "40% brighter": (change_brightness, 1.4),
    "10% colder": (change_warmth, -0.1),
    "5% warmer": (change_warmth, 0.05),
    "10% warmer": (change_warmth, 0.1),
    "20% warmer": (change_warmth, 0.2),
}
# About 4 and 9 units of redness on light skin, and 3 and 7 on medium skin.
REDNESS_CHANGES: dict[str, tuple[Callable, float]] = {
    "Redder patch, mild": (redden_centre, 0.12),
    "Redder patch, strong": (redden_centre, 0.25),
}


def run_light_memory_test(
    originals: DescribedCases, changed: dict[str, np.ndarray]
) -> None:
    """Compare each first photo with the same photo under another light."""
    answers = _answers_by_fold(originals, originals.numbers)
    for band in ("light", "medium"):
        chosen = originals.band == band
        print(f"\n{band.upper()} SKIN, {chosen.sum()} photos")
        print(
            f"{'Light':<16}{'Similarity':>12}{'Recognised':>12}{'Answer changed':>16}"
        )
        for name, numbers in changed.items():
            similarity, recognised = compare(originals.numbers, numbers)
            new_answers = _answers_by_fold(originals, numbers)
            print(
                f"{name:<16}{np.median(similarity[chosen]):>12.3f}"
                f"{recognised[chosen].mean():>12.0%}"
                f"{(new_answers != answers)[chosen].mean():>16.0%}"
            )


def run_reference_checks(
    originals: DescribedCases,
    changed: dict[str, np.ndarray],
    second_rows: np.ndarray,
    second_photos: np.ndarray,
) -> None:
    """Show what a similarity means, and whether DINOv2 notices redder skin.

    A useful model ignores the light but notices redness. One that ignores both
    cannot follow a flare.
    """
    print(
        f"{'Compared with the original photo':<36}{'Similarity':>12}{'Recognised':>12}"
    )
    for name, numbers in changed.items():
        _show_reference(name, *compare(originals.numbers, numbers))

    similarities = second_photos @ originals.numbers.T
    own = similarities[np.arange(len(second_rows)), second_rows]
    recognised = similarities.argmax(axis=1) == second_rows
    _show_reference("Second real photo, same case", own, recognised)

    between_cases = originals.numbers @ originals.numbers.T
    others = between_cases[~np.eye(len(originals), dtype=bool)]
    print(f"{'Photo of another case':<36}{np.median(others):>12.3f}")


def _show_reference(name: str, similarity: np.ndarray, recognised: np.ndarray) -> None:
    print(f"{name:<36}{np.median(similarity):>12.3f}{recognised.mean():>12.0%}")


def compare(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give each row's similarity, and whether its closest original is its own."""
    similarities = after @ before.T
    own = np.arange(len(before))
    return similarities[own, own], similarities.argmax(axis=1) == own


def _answers_by_fold(originals: DescribedCases, numbers: np.ndarray) -> np.ndarray:
    """Ask a classifier that never saw the case, only trained on original photos."""
    answers = np.zeros(len(originals), dtype=bool)
    for fold in np.unique(originals.fold):
        tested = originals.fold == fold
        answers[tested] = train(originals.keep(~tested)).predict(numbers[tested])
    return answers
