from dataclasses import dataclass

FLARE_LEVELS = range(5)
STRESS_LEVELS = range(1, 6)
HOURS_IN_A_DAY = 24
FIRST_FLARE_LEVEL = 2


@dataclass(frozen=True)
class DailyLog:
    """What one person reports for one day. None means they did not answer.

    Only the flare level feeds the forecast. The other answers are kept, because
    more real logs are needed to learn whether they help.
    """

    flare_level: int | None = None
    stress: int | None = None
    sleep_hours: float | None = None
    has_period: bool = False
    uses_retinoid: bool = False
    uses_lightening_product: bool | None = None

    def __post_init__(self) -> None:
        if self.flare_level is not None and self.flare_level not in FLARE_LEVELS:
            raise ValueError(f"Flare level must be 0 to 4, not {self.flare_level}")
        if self.stress is not None and self.stress not in STRESS_LEVELS:
            raise ValueError(f"Stress must be 1 to 5, not {self.stress}")
        if self.sleep_hours is not None and not (
            0 <= self.sleep_hours <= HOURS_IN_A_DAY
        ):
            raise ValueError(f"Sleep must be 0 to 24 hours, not {self.sleep_hours}")

    @property
    def is_rated(self) -> bool:
        return self.flare_level is not None

    @property
    def is_flare(self) -> bool:
        return self.flare_level is not None and self.flare_level >= FIRST_FLARE_LEVEL


@dataclass(frozen=True)
class PersonHistory:
    """One log per calendar day, oldest first. A missed day is an empty log."""

    person_id: str
    logs: tuple[DailyLog, ...]
