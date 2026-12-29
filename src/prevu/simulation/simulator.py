"""Creates people who do not exist, and the daily logs they would write."""

import math
from dataclasses import dataclass

import numpy as np

from prevu.intake.cycle import is_premenstrual
from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.simulation.skin_rules import Sensitivity, SkinState, next_skin_state

SHARE_WITH_CYCLE = 0.75
SHARE_IRREGULAR = 0.3
SHARE_PREMENSTRUAL_FLARES = 0.5
SHARE_STARTING_RETINOID = 0.15
SHARE_USING_LIGHTENING = 0.27
RETINOID_ADAPTATION_DAYS = 14
DAILY_CHANCE = 0.3
REPORTING_ERROR = 0.35
WARM_UP_DAYS = 30


@dataclass(frozen=True)
class SimulatedPerson:
    """The hidden traits of one simulated person."""

    person_id: str
    sensitivity: Sensitivity
    usual_cycle_length: int | None
    cycle_variation: float
    usual_stress: float
    usual_sleep: float
    retinoid_start: int | None
    lightening_start: int | None


def create_person(
    person_id: str, days: int, rng: np.random.Generator
) -> SimulatedPerson:
    """Draw the traits of one person at random."""
    has_cycle = rng.random() < SHARE_WITH_CYCLE
    flares_before_period = has_cycle and rng.random() < SHARE_PREMENSTRUAL_FLARES
    is_irregular = rng.random() < SHARE_IRREGULAR
    starts_retinoid = rng.random() < SHARE_STARTING_RETINOID
    uses_lightening = rng.random() < SHARE_USING_LIGHTENING
    return SimulatedPerson(
        person_id=person_id,
        sensitivity=Sensitivity(
            usual_irritation=rng.uniform(0.05, 0.25),
            premenstrual=rng.uniform(0.25, 0.55) if flares_before_period else 0.0,
            stress=rng.uniform(0.0, 0.12),
            short_sleep=rng.uniform(0.0, 0.12),
            new_retinoid=rng.uniform(0.2, 0.6),
        ),
        usual_cycle_length=int(rng.integers(25, 33)) if has_cycle else None,
        cycle_variation=5.0 if is_irregular else 1.0,
        usual_stress=rng.uniform(2.0, 4.0),
        usual_sleep=rng.uniform(6.0, 8.0),
        retinoid_start=int(rng.integers(0, days)) if starts_retinoid else None,
        lightening_start=int(rng.integers(-60, days)) if uses_lightening else None,
    )


def simulate_history(
    person: SimulatedPerson, days: int, rng: np.random.Generator
) -> PersonHistory:
    """Write the logs one person would keep, after an unrecorded warm-up."""
    cycle_days = _simulate_cycle_days(person, WARM_UP_DAYS + days + 1, rng)
    state = SkinState(inflammation=0.5)
    logs = []
    for step in range(WARM_UP_DAYS + days):
        day = step - WARM_UP_DAYS
        log = _write_log(person, state, day, cycle_days[step], rng)
        logs.append(log)
        state = next_skin_state(
            state,
            log,
            person.sensitivity,
            is_premenstrual(cycle_days[step + 1], person.usual_cycle_length),
            _retinoid_irritation(person, day),
            rng.normal(0, DAILY_CHANCE),
        )
    return PersonHistory(
        person.person_id, person.usual_cycle_length, tuple(logs[WARM_UP_DAYS:])
    )


def simulate_people(count: int, days: int, seed: int) -> list[PersonHistory]:
    """Create several people and their logs. The same seed gives the same people."""
    rng = np.random.default_rng(seed)
    return [
        simulate_history(create_person(f"S{number:05d}", days, rng), days, rng)
        for number in range(count)
    ]


def _write_log(
    person: SimulatedPerson,
    state: SkinState,
    day: int,
    cycle_day: int | None,
    rng: np.random.Generator,
) -> DailyLog:
    felt_level = round(state.inflammation + rng.normal(0, REPORTING_ERROR))
    return DailyLog(
        flare_level=int(np.clip(felt_level, 0, 3)),
        stress=int(np.clip(round(rng.normal(person.usual_stress, 0.9)), 1, 5)),
        sleep_hours=round(
            float(np.clip(rng.normal(person.usual_sleep, 1.0), 3, 11)), 1
        ),
        cycle_day=cycle_day,
        uses_retinoid=person.retinoid_start is not None
        and day >= person.retinoid_start,
        uses_lightening_product=(
            person.lightening_start is not None and day >= person.lightening_start
        ),
    )


def _retinoid_irritation(person: SimulatedPerson, day: int) -> float:
    if person.retinoid_start is None or day < person.retinoid_start:
        return 0.0
    return math.exp(-(day - person.retinoid_start) / RETINOID_ADAPTATION_DAYS)


def _simulate_cycle_days(
    person: SimulatedPerson, days: int, rng: np.random.Generator
) -> list[int | None]:
    if person.usual_cycle_length is None:
        return [None] * days
    cycle_days: list[int | None] = []
    first_day = int(rng.integers(1, person.usual_cycle_length + 1))
    while len(cycle_days) < days:
        variation = rng.normal(0, person.cycle_variation)
        length = max(first_day, round(person.usual_cycle_length + variation), 15)
        cycle_days.extend(range(first_day, length + 1))
        first_day = 1
    return cycle_days[:days]
