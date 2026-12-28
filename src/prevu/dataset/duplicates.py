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