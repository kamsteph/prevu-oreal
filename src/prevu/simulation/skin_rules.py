"""How simulated skin changes from one day to the next.

Studies give the direction of each effect. The strengths are our own choices,
so results obtained with these rules must always be labelled "simulated".
"""

from dataclasses import dataclass

from prevu.intake.daily_log import ENOUGH_SLEEP_HOURS, NEUTRAL_STRESS, DailyLog

HEALTHY_BARRIER = 1.0
INFLAMMATION_KEPT = 0.75
BARRIER_RECOVERY = 0.05
LIGHTENING_DAMAGE = 0.03
WEAK_BARRIER_EFFECT = 1.0


@dataclass(frozen=True)
class SkinState:
    """The hidden condition of the skin, never seen directly in a log."""

    inflammation: float
    barrier: float = HEALTHY_BARRIER


@dataclass(frozen=True)
class Sensitivity:
    """How strongly one person reacts to each event."""

    usual_irritation: float
    premenstrual: float
    stress: float
    short_sleep: float
    new_retinoid: float


def next_skin_state(
    state: SkinState,
    log: DailyLog,
    sensitivity: Sensitivity,
    is_premenstrual_tomorrow: bool,
    retinoid_irritation: float,
    chance: float,
) -> SkinState:
    """Move the skin from today to tomorrow."""
    short_sleep = max(0.0, ENOUGH_SLEEP_HOURS - log.sleep_hours)
    irritation = (
        sensitivity.usual_irritation
        + sensitivity.premenstrual * is_premenstrual_tomorrow
        + sensitivity.stress * (log.stress - NEUTRAL_STRESS)
        + sensitivity.short_sleep * short_sleep
        + sensitivity.new_retinoid * retinoid_irritation
    )
    weakness = HEALTHY_BARRIER - state.barrier
    inflammation = (
        INFLAMMATION_KEPT * state.inflammation
        + irritation * (1 + WEAK_BARRIER_EFFECT * weakness)
        + chance
    )

    damage = LIGHTENING_DAMAGE if log.uses_lightening_product else 0.0
    barrier = state.barrier + BARRIER_RECOVERY * weakness - damage * state.barrier
    return SkinState(inflammation, barrier)
