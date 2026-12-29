PREMENSTRUAL_DAYS = 7


def is_premenstrual(cycle_day: int | None, usual_cycle_length: int | None) -> bool:
    """Tell whether a day falls in the week before the expected period."""
    if cycle_day is None or usual_cycle_length is None:
        return False
    return cycle_day > usual_cycle_length - PREMENSTRUAL_DAYS


def expected_cycle_day(
    cycle_day: int | None, usual_cycle_length: int | None, days_ahead: int
) -> int | None:
    """Estimate the cycle day some days from now."""
    if cycle_day is None or usual_cycle_length is None:
        return None
    if cycle_day >= usual_cycle_length:
        return days_ahead
    return (cycle_day + days_ahead - 1) % usual_cycle_length + 1
