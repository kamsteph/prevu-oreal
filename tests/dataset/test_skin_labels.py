import pytest

from prevu.dataset.skin_labels import find_main_label, is_eczema, select_labelled_cases

PARTS = "body_parts_arm,body_parts_head_or_neck"
CASES = f"""case_id,image_1_path,image_2_path,image_3_path,{PARTS}
arm,a.png,a.png,b.png,YES,
face,c.png,,,YES,YES
disputed,d.png,,,YES,
unlabelled,e.png,,,YES,
"""
PREPARED = """case_id,tone,reliability,band,group,fold
arm,2.0,agreed,light,1,3
face,2.0,agreed,light,2,1
disputed,,disputed,unclear,3,1
unlabelled,2.0,agreed,light,4,1
"""
LABELS = """case_id,weighted_skin_condition_label
arm,"{'Tinea': 0.4, 'Allergic Contact Dermatitis': 0.6}"
face,{'Eczema': 1.0}
disputed,{'Eczema': 1.0}
unlabelled,{}
"""


def test_only_clear_cases_without_a_face_are_kept(tmp_path):
    paths = [tmp_path / name for name in ("cases.csv", "prepared.csv", "labels.csv")]
    for path, content in zip(paths, (CASES, PREPARED, LABELS), strict=True):
        path.write_text(content, encoding="utf-8")

    [case] = select_labelled_cases(*paths)

    assert (case.case_id, case.fold, case.is_eczema) == ("arm", 3, True)
    assert case.photos == ("a.png", "b.png")


@pytest.mark.parametrize("cell", ["", "{}"])
def test_a_case_can_have_no_label(cell):
    assert find_main_label(cell) is None


def test_eczema_and_dermatitis_count_as_the_same_answer():
    assert is_eczema("Eczema") and is_eczema("Allergic Contact Dermatitis")
    assert not is_eczema("Psoriasis")
