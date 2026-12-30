"""Small hand-written histories that check the code. They never train the app."""

from prevu.intake.daily_log import DailyLog, PersonHistory


def make_history(levels: list[int | None], person_id: str = "P1") -> PersonHistory:
    return PersonHistory(
        person_id, tuple(DailyLog(flare_level=level) for level in levels)
    )


def make_people() -> list[PersonHistory]:
    """People who are often calm, often in a flare, or change every five days."""
    patterns = {
        "calm": [0, 0, 1, 0, None, 1, 0, 0, 2, 0],
        "flaring": [3, 4, 3, None, 2, 3, 3, 4, 1, 3],
        "changing": [0, 0, 1, 0, 1, 3, 3, 2, 3, None],
    }
    return [
        make_history(pattern[start:] + pattern * 4, f"{name}-{start}")
        for name, pattern in patterns.items()
        for start in (0, 2, 5, 6, 7)
        if pattern[start] is not None
    ]
