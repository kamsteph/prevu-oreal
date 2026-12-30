import pytest

from prevu.dataset.flaredown import ACNE, read_histories

HEADER = (
    "user_id,age,sex,country,checkin_date,"
    "trackable_id,trackable_type,trackable_name,trackable_value"
)


@pytest.fixture
def write_export(tmp_path):
    def write(*rows: tuple[str, str, str, str, str]):
        path = tmp_path / "export.csv"
        lines = [
            f"{person},30,female,CA,{day},1,{kind},{name},{value}"
            for person, day, kind, name, value in rows
        ]
        path.write_text("\n".join([HEADER, *lines]), encoding="utf-8")
        return path

    return write


def test_a_missed_day_becomes_an_empty_log(write_export):
    path = write_export(
        ("A", "2016-02-28", "Condition", "Eczema", "1"),
        ("A", "2016-03-01", "Condition", "Eczema", "3"),
    )

    [history] = read_histories(path)

    assert [log.flare_level for log in history.logs] == [1, None, 3]


def test_the_worst_problem_of_the_day_counts(write_export):
    path = write_export(
        ("A", "2016-03-01", "Symptom", "Itchy skin", "1"),
        ("A", "2016-03-01", "Condition", "Acne", "4"),
    )

    [history] = read_histories(path)

    assert history.logs[0].flare_level == 4


def test_periods_are_read_even_on_days_without_a_rating(write_export):
    path = write_export(
        ("A", "2016-03-01", "Condition", "Acne", "1"),
        ("A", "2016-03-02", "Tag", "period", ""),
        ("A", "2016-03-03", "Condition", "Acne", "1"),
    )

    [history] = read_histories(path)

    assert [log.has_period for log in history.logs] == [False, True, False]


@pytest.mark.parametrize(
    ("kind", "name", "value"),
    [
        ("Symptom", "Crash day", "2"),
        ("Symptom", "Itchy throat", "2"),
        ("Symptom", "Itchy eyes", "2"),
        ("Treatment", "Acne cream", "2"),
        ("Condition", "Acne", ""),
        ("Condition", "Acne", "9"),
    ],
)
def test_other_rows_are_ignored(write_export, kind, name, value):
    path = write_export(("A", "2016-03-01", kind, name, value))

    assert read_histories(path) == []


def test_acne_can_be_read_alone(write_export):
    path = write_export(
        ("A", "2016-03-01", "Condition", "Eczema", "1"),
        ("B", "2016-03-01", "Condition", "Cystic acne", "1"),
    )

    assert [history.person_id for history in read_histories(path, ACNE)] == ["B"]
