"""Finds how much the light can change before the same skin looks redder or calmer."""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from prevu.dataset.photo_selection import SelectedCase
from prevu.image.light_changes import change_brightness, change_warmth
from prevu.image.photo_check import PhotoAdvice, check_photo
from prevu.image.skin_color import SkinColor, load_photo, measure_skin_color

BRIGHTNESS_FACTORS = (0.4, 0.6, 0.7, 0.8, 0.9, 1.1, 1.2, 1.4, 1.6)
WARMTH_AMOUNTS = (-0.2, -0.1, -0.05, -0.02, 0.02, 0.05, 0.1, 0.2)
# Published just-noticeable colour difference, in CIELAB units.
NOTICEABLE_DIFFERENCE = 2.0


def run_light_test(cases: list[SelectedCase], photos_folder: Path) -> None:
    """Change the light of each photo and show how much its redness moves."""
    for band, photo_pairs in _load_pairs(cases, photos_folder).items():
        first_photos = [pair[0] for pair in photo_pairs]
        print(f"\n{band.upper()} SKIN, {len(first_photos)} photos")
        _show_changes("Brightness", first_photos, change_brightness, BRIGHTNESS_FACTORS)
        _show_changes("Warmth", first_photos, change_warmth, WARMTH_AMOUNTS)
        _show_real_pairs(photo_pairs)


def run_pair_check(cases: list[SelectedCase], photos_folder: Path) -> None:
    """Try the photo check on two real photos of the same case."""
    for band, photo_pairs in _load_pairs(cases, photos_folder).items():
        redness_changes: dict[bool, list[float]] = {True: [], False: []}
        for first_photo, second_photo in photo_pairs:
            first = measure_skin_color(first_photo)
            second = measure_skin_color(second_photo)
            accepted = check_photo(first, second) == PhotoAdvice.ACCEPTED
            redness_changes[accepted].append(abs(second.redness - first.redness))

        print(f"\n{band.upper()} SKIN, {len(photo_pairs)} pairs")
        for accepted, changes in redness_changes.items():
            label = "Accepted" if accepted else "Refused"
            misleading = np.mean(np.array(changes) > NOTICEABLE_DIFFERENCE)
            middle = np.median(changes)
            print(
                f"{label:<10}{len(changes):>4} pairs, redness moves by {middle:.1f}, "
                f"visibly different in {misleading:.0%}"
            )


def _load_pairs(
    cases: list[SelectedCase], photos_folder: Path
) -> dict[str, list[list[np.ndarray]]]:
    """Load both photos of each case, by tone band. Leave out missing photos."""
    pairs: dict[str, list[list[np.ndarray]]] = {}
    for case in cases:
        files = [photo_file(photos_folder, photo) for photo in case.photos]
        if all(file.exists() for file in files):
            pairs.setdefault(case.band, []).append([load_photo(file) for file in files])
    loaded = sum(len(band_pairs) for band_pairs in pairs.values())
    print(f"{loaded} of {len(cases)} cases have both photos.")
    return pairs


def photo_file(photos_folder: Path, photo: str) -> Path:
    """Find a photo by its file name, whatever folder the table mentions."""
    return photos_folder / Path(photo).name


def _show_changes(
    name: str,
    photos: list[np.ndarray],
    change: Callable[[np.ndarray, float], np.ndarray],
    amounts: tuple[float, ...],
) -> None:
    originals = [measure_skin_color(photo) for photo in photos]
    print(
        f"{name:<12}{'Lightness':>11}{'Yellowness':>12}{'Redness':>10}{'Misleading':>12}"
    )
    for amount in amounts:
        changed = [measure_skin_color(change(photo, amount)) for photo in photos]
        _show_row(f"{amount:g}", originals, changed)


def _show_real_pairs(photo_pairs: list[list[np.ndarray]]) -> None:
    first = [measure_skin_color(pair[0]) for pair in photo_pairs]
    second = [measure_skin_color(pair[1]) for pair in photo_pairs]
    print("Two real photos of the same case, middle size of the difference")
    _show_row("real pair", first, second, use_size=True)


def _show_row(
    label: str, before: list[SkinColor], after: list[SkinColor], use_size: bool = False
) -> None:
    """Show the middle change, and the share of photos whose redness visibly changed."""
    changes = np.array(
        [
            (
                a.lightness - b.lightness,
                a.yellowness - b.yellowness,
                a.redness - b.redness,
            )
            for b, a in zip(before, after, strict=True)
        ]
    )
    lightness, yellowness, redness = np.median(
        np.abs(changes) if use_size else changes, 0
    )
    misleading = np.mean(np.abs(changes[:, 2]) > NOTICEABLE_DIFFERENCE)
    print(
        f"{label:<12}{lightness:>11.1f}{yellowness:>12.1f}{redness:>10.1f}{misleading:>12.0%}"
    )
