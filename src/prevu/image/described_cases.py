"""The numbers that describe each case, ready for the tone test and the light test."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from prevu.dataset.skin_labels import LabelledCase
from prevu.image.light_test import photo_file
from prevu.image.skin_color import load_photo

Describe = Callable[[Iterable[np.ndarray]], np.ndarray]


@dataclass(frozen=True)
class DescribedCases:
    """One row per case. The arrays all have the same order."""

    numbers: np.ndarray
    is_eczema: np.ndarray
    band: np.ndarray
    fold: np.ndarray

    def keep(self, chosen: np.ndarray) -> "DescribedCases":
        return DescribedCases(
            *(getattr(self, field.name)[chosen] for field in fields(self))
        )

    def join(self, other: "DescribedCases") -> "DescribedCases":
        return DescribedCases(
            *(
                np.concatenate([getattr(self, field.name), getattr(other, field.name)])
                for field in fields(self)
            )
        )

    def __len__(self) -> int:
        return len(self.fold)


def describe_cases(
    cases: list[LabelledCase], photos_folder: Path, describe: Describe
) -> DescribedCases:
    """Describe all photos of each case, and average them into one row per case."""
    files = [
        (row, file)
        for row, case in enumerate(cases)
        for file in _find_files(case, photos_folder)
    ]
    rows = np.array([row for row, _ in files])
    numbers = describe(load_photo(file) for _, file in files)
    found = np.unique(rows)
    average = np.stack([numbers[rows == row].mean(axis=0) for row in found])
    return _join_answers([cases[row] for row in found], average)


def describe_first_photos(
    cases: list[LabelledCase],
    photos_folder: Path,
    describe: Describe,
    light_changes: dict[str, tuple[Callable, float]],
) -> tuple[DescribedCases, dict[str, np.ndarray]]:
    """Describe the first photo of each case, then again under each other light."""
    found = [
        (case, files[0])
        for case in cases
        if (files := _find_files(case, photos_folder))
    ]
    originals = _join_answers(
        [case for case, _ in found], describe(load_photo(file) for _, file in found)
    )
    changed = {
        name: describe(change(load_photo(file), amount) for _, file in found)
        for name, (change, amount) in light_changes.items()
    }
    return originals, changed


def describe_second_photos(
    cases: list[LabelledCase], photos_folder: Path, describe: Describe
) -> tuple[np.ndarray, np.ndarray]:
    """Describe another real photo of the same skin.

    Give the row of each case in describe_first_photos, then the numbers.
    """
    all_files = [files for case in cases if (files := _find_files(case, photos_folder))]
    rows = np.array([row for row, files in enumerate(all_files) if len(files) > 1])
    return rows, describe(load_photo(all_files[row][1]) for row in rows)


def _find_files(case: LabelledCase, photos_folder: Path) -> list[Path]:
    files = [photo_file(photos_folder, photo) for photo in case.photos]
    return [file for file in files if file.exists()]


def _join_answers(cases: list[LabelledCase], numbers: np.ndarray) -> DescribedCases:
    return DescribedCases(
        numbers,
        np.array([case.is_eczema for case in cases]),
        np.array([case.band for case in cases]),
        np.array([case.fold for case in cases]),
    )
