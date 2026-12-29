from pathlib import Path

from prevu.dataset.duplicates import (
    find_missing_photos,
    find_repeated_photos,
    find_shared_photos,
    group_cases,
    link_cases,
)


def test_only_missing_photos_are_listed(tmp_path):
    existing = tmp_path / "existing.png"
    existing.write_bytes(b"photo")
    missing = tmp_path / "missing.png"

    assert find_missing_photos([existing, missing]) == [missing]


def test_only_repeated_photos_are_grouped(tmp_path):
    first = tmp_path / "a.png"
    copy = tmp_path / "b.png"
    different = tmp_path / "c.png"
    first.write_bytes(b"same photo")
    copy.write_bytes(b"same photo")
    different.write_bytes(b"another photo")

    repeated = find_repeated_photos([first, copy, different])

    assert list(repeated.values()) == [[first, copy]]


def test_merging_groups_moves_every_case_in_them():
    case_ids = ["A", "B", "C", "D", "E"]
    linked_cases = [["A", "B"], ["C", "D"], ["B", "C"]]

    groups = group_cases(case_ids, linked_cases)

    assert groups == {"A": 1, "B": 1, "C": 1, "D": 1, "E": 5}


def test_repeated_photos_link_their_cases():
    repeated_photos = {
        "f1": [Path("p1.png"), Path("p2.png")],
        "f2": [Path("p3.png"), Path("p4.png")],
    }
    cases_by_photo = {
        Path("p1.png"): ["A"],
        Path("p2.png"): ["B"],
        Path("p3.png"): ["B"],
        Path("p4.png"): ["C"],
        Path("p5.png"): ["D"],
    }

    assert link_cases(repeated_photos, cases_by_photo) == [["A", "B"], ["B", "C"]]


def test_only_photos_in_several_cases_are_shared():
    cases_by_photo = {Path("p1.png"): ["A", "B"], Path("p2.png"): ["B"]}

    assert find_shared_photos(cases_by_photo) == {Path("p1.png"): ["A", "B"]}
