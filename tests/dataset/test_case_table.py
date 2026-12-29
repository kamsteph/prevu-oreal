from pathlib import Path

from prevu.dataset.case_table import build_case_records, write_case_records

LIGHT_RATINGS = {f"light_{number}": (2, 2) for number in range(10)}
UNCLEAR_RATINGS = {f"unclear_{number}": (3, 7) for number in range(5)}
RATINGS_BY_CASE = LIGHT_RATINGS | UNCLEAR_RATINGS
CASES_BY_PHOTO = {
    Path("shared.png"): ["light_0", "unclear_0"],
    Path("single.png"): ["light_1"],
}


def test_cases_sharing_a_photo_get_the_same_group_and_fold():
    records = build_case_records(RATINGS_BY_CASE, CASES_BY_PHOTO)

    by_case = {record.case_id: record for record in records}
    assert len(by_case) == len(RATINGS_BY_CASE)
    assert by_case["light_0"].group == by_case["unclear_0"].group
    assert by_case["light_0"].fold == by_case["unclear_0"].fold


def test_disputed_cases_are_kept_as_unclear():
    records = build_case_records(RATINGS_BY_CASE, CASES_BY_PHOTO)

    disputed = [record for record in records if record.reliability == "disputed"]
    assert len(disputed) == len(UNCLEAR_RATINGS)
    assert all(record.tone is None and record.band == "unclear" for record in disputed)


def test_saved_table_has_a_header_and_one_row_per_case(tmp_path):
    table_path = tmp_path / "prepared.csv"
    records = build_case_records(RATINGS_BY_CASE, CASES_BY_PHOTO)

    write_case_records(records, table_path)

    lines = table_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "case_id,tone,reliability,band,group,fold"
    assert len(lines) == len(RATINGS_BY_CASE) + 1
