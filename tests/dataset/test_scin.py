from pathlib import Path

from prevu.dataset.scin import read_case_by_photo


def test_each_photo_is_matched_to_its_case(tmp_path):
    table_path = tmp_path / "cases.csv"
    table_path.write_text(
        "case_id,image_1_path,image_2_path,image_3_path\n"
        "-1000600354148496558,p1.png,p2.png,\n"
        "22,p3.png,,\n",
        encoding="utf-8",
    )

    assert read_case_by_photo(table_path) == {
        Path("p1.png"): "-1000600354148496558",
        Path("p2.png"): "-1000600354148496558",
        Path("p3.png"): "22",
    }