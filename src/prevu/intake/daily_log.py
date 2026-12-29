from dataclasses import dataclass

FLARE_LEVELS = range(4)
STRESS_LEVELS = range(1, 6)
HOURS_IN_A_DAY = 24
FIRST_FLARE_LEVEL = 2
NEUTRAL_STRESS = 3
ENOUGH_SLEEP_HOURS = 7


@dataclass(frozen=True)
class DailyLog:
    """What one person reports for one day."""

    flare_level: int
    stress: int
    sleep_hours: float
    cycle_day: int | None = None
    uses_retinoid: bool = False
    uses_lightening_product: bool | None = False

    def __post_init__(self) -> None:
        if self.flare_level not in FLARE_LEVELS:
            raise ValueError(f"Flare level must be 0 to 3, not {self.flare_level}")
        if self.stress not in STRESS_LEVELS:
            raise ValueError(f"Stress must be 1 to 5, not {self.stress}")
        if not 0 <= self.sleep_hours <= HOURS_IN_A_DAY:
            raise ValueError(f"Sleep must be 0 to 24 hours, not {self.sleep_hours}")
        if self.cycle_day is not None and self.cycle_day < 1:
            raise ValueError(f"Cycle day starts at 1, not {self.cycle_day}")

    @property
    def is_flare(self) -> bool:
        return self.flare_level >= FIRST_FLARE_LEVEL


@dataclass(frozen=True)
class PersonHistory:
    """One person's daily logs, oldest first, without missing days."""

    person_id: str
    usual_cycle_length: int | None
    logs: tuple[DailyLog, ...]
