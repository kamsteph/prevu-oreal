import numpy as np

from prevu.intake.cycle import is_premenstrual
from prevu.intake.daily_log import DailyLog
from prevu.simulation.simulator import simulate_people
from prevu.simulation.skin_rules import Sensitivity, SkinState, next_skin_state

CALM_PERSON = Sensitivity(
    usual_irritation=0.2, premenstrual=0, stress=0, short_sleep=0, new_retinoid=0
)


def _tomorrow(state: SkinState, log: DailyLog) -> SkinState:
    return next_skin_state(
        state,
        log,
        CALM_PERSON,
        is_premenstrual_tomorrow=False,
        retinoid_irritation=0,
        chance=0,
    )


def test_lightening_products_weaken_the_barrier():
    log = DailyLog(flare_level=0, stress=3, sleep_hours=8, uses_lightening_product=True)

    assert _tomorrow(SkinState(inflammation=1), log).barrier < 1


def test_the_same_trigger_hurts_more_on_a_weak_barrier():
    log = DailyLog(flare_level=0, stress=3, sleep_hours=8)

    healthy = _tomorrow(SkinState(inflammation=1, barrier=1), log)
    weak = _tomorrow(SkinState(inflammation=1, barrier=0.5), log)

    assert weak.inflammation > healthy.inflammation


def test_the_same_seed_creates_the_same_people():
    assert simulate_people(3, days=20, seed=7) == simulate_people(3, days=20, seed=7)


def test_flares_are_more_common_before_a_period():
    before_period, other_days = [], []
    for history in simulate_people(200, days=56, seed=7):
        if history.usual_cycle_length is None:
            continue
        for log in history.logs:
            if is_premenstrual(log.cycle_day, history.usual_cycle_length):
                before_period.append(log.is_flare)
            else:
                other_days.append(log.is_flare)

    assert np.mean(before_period) > 1.3 * np.mean(other_days)
