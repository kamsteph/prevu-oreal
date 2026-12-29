from pathlib import Path

from prevu.dataset.scin import read_cases_by_photo, read_tone_ratings


def test_each_photo_lists_every_case_that_contains_it(tmp_path):
    table_path = tmp_path / "cases.csv"
    table_path.write_text(
        "case_id,image_1_path,image_2_path,image_3_path\n"
        "-1000600354148496558,p1.png,,\n"
        "22,p1.png,p2.png,\n",
        encoding="utf-8",
    )

    assert read_cases_by_photo(table_path) == {
        Path("p1.png"): ["-1000600354148496558", "22"],
        Path("p2.png"): ["22"],
    }


def test_empty_tone_ratings_are_read_as_none(tmp_path):
    table_path = tmp_path / "labels.csv"
    table_path.write_text(
        "case_id,monk_skin_tone_label_india,monk_skin_tone_label_us\n"
        "A,3,4\n"
        "B,6,\n"
        "C,,\n",
        encoding="utf-8",
    )

    assert read_tone_ratings(table_path) == {
        "A": (3, 4),
        "B": (6, None),
        "C": (None, None),
    }
