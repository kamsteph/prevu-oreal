import hashlib
from pathlib import Path
from collections import defaultdict

def fingerprint_photo(path: Path) -> str:
    """Return a text that is identical for photos with identical content."""
    return hashlib.sha256(path.read_bytes()).hexdigest()

def find_missing_photos(paths: list[Path]) -> list[Path]:
    """Return the paths that have no file."""
    return [path for path in paths if not path.is_file()]

def find_repeated_photos(paths: list[Path]) -> dict[str, list[Path]]:
    """Group photos with identical content, keeping only repeated ones."""
    photos_by_fingerprint = defaultdict(list)

    for path in paths:
        photos_by_fingerprint[fingerprint_photo(path)].append(path)
    return {
        fingerprint: photos
        for fingerprint, photos in photos_by_fingerprint.items()
        if len(photos) > 1
    }

def link_cases(
        repeated_photos: dict[str, list[Path]],
        cases_by_photo: dict[Path, list[str]],
) -> list[list[str]]:
    """List the cases that share each repeated photo."""
    linked_cases = []
    for photos in repeated_photos.values():
        cases = [case for photo in photos for case in cases_by_photo[photo]]
        linked_cases.append(cases)
    return linked_cases

def group_cases(
        case_ids: list[str],
        linked_cases: list[list[str]],
) -> dict[str, int]:
    """Give the same group number to cases linked by shared photos."""
    group_by_case = {
        case_id: number for number, case_id in enumerate(case_ids, start=1)
    }

    for cases in linked_cases:
        groups_to_merge = {group_by_case[case_id] for case_id in cases}
        merged_group = min(groups_to_merge)

        for case_id, group in group_by_case.items():
            if group in groups_to_merge:
                group_by_case[case_id] = merged_group

    return group_by_case

def find_shared_photos(
        cases_by_photo: dict[Path, list[str]],
) -> dict[Path, list[str]]:
    """Keep only the photos that belong to more than one case."""
    return {photo: cases for photo, cases in cases_by_photo.items() if len(cases) > 1}


