from prevu.dataset.photo_selection import select_cases

CASES = """case_id,image_1_path,image_2_path,image_3_path,body_parts_arm,body_parts_head_or_neck
A,a1.png,a2.png,a3.png,YES,
B,b1.png,b2.png,,YES,
one_photo,c1.png,,,YES,
face,d1.png,d2.png,,YES,YES
disputed,e1.png,e2.png,,YES,
same_photo,f1.png,f1.png,,YES,
"""
PREPARED = """case_id,reliability,band
A,agreed,light
B,agreed,medium
one_photo,agreed,light
face,agreed,light
disputed,disputed,light
same_photo,agreed,medium
"""


def test_only_comparable_and_private_cases_are_selected(tmp_path):
    cases_path = tmp_path / "cases.csv"
    prepared_path = tmp_path / "prepared.csv"
    cases_path.write_text(CASES, encoding="utf-8")
    prepared_path.write_text(PREPARED, encoding="utf-8")

    selected = select_cases(
        cases_path, prepared_path, bands=("light", "medium"), cases_per_band=5
    )

    assert [(case.case_id, case.photos) for case in selected] == [
        ("A", ("a1.png", "a2.png")),
        ("B", ("b1.png", "b2.png")),
    ]
