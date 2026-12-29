from collections import Counter

from prevu.dataset.splits import FOLD_COUNT, assign_folds

LIGHT_CASES = [f"light_{number}" for number in range(40)]
DARK_CASES = [f"dark_{number}" for number in range(10)]
BAND_BY_CASE = dict.fromkeys(LIGHT_CASES, "light") | dict.fromkeys(DARK_CASES, "dark")
OWN_GROUPS = {case_id: number for number, case_id in enumerate(BAND_BY_CASE)}


def test_every_case_is_tested_once():
    fold_by_case = assign_folds(BAND_BY_CASE, OWN_GROUPS)

    assert fold_by_case.keys() == BAND_BY_CASE.keys()
    assert set(fold_by_case.values()) == set(range(1, FOLD_COUNT + 1))


def test_cases_of_the_same_group_stay_together():
    groups = OWN_GROUPS | {"light_0": 1000, "light_1": 1000, "dark_0": 1000}

    fold_by_case = assign_folds(BAND_BY_CASE, groups)

    assert fold_by_case["light_0"] == fold_by_case["light_1"] == fold_by_case["dark_0"]


def test_dark_cases_are_spread_across_folds():
    fold_by_case = assign_folds(BAND_BY_CASE, OWN_GROUPS)

    dark_per_fold = Counter(fold_by_case[case_id] for case_id in DARK_CASES)

    assert dark_per_fold == {1: 2, 2: 2, 3: 2, 4: 2, 5: 2}