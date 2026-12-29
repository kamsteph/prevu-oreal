from sklearn.model_selection import StratifiedGroupKFold

FOLD_COUNT = 5
SHUFFLE_SEED = 42


def assign_folds(
        band_by_case: dict[str, str],
        group_by_case: dict[str, int],
) -> dict[str, int]:
    """Choose the one fold in which each case is tested."""
    case_ids = list(band_by_case)
    bands = [band_by_case[case_id] for case_id in case_ids]
    groups = [group_by_case[case_id] for case_id in case_ids]
    splitter = StratifiedGroupKFold(
        n_splits=FOLD_COUNT, shuffle=True, random_state=SHUFFLE_SEED
    )

    fold_by_case = {}
    for fold, (_, test_positions) in enumerate(
            splitter.split(case_ids, bands, groups), start=1
    ):
        for position in test_positions:
            fold_by_case[case_ids[position]] = fold
    return fold_by_case