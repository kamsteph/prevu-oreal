from dataclasses import replace

import numpy as np
import pytest

from prevu.prediction.baselines import LikeTodayForecast, PersonalAverageForecast
from prevu.prediction.evaluation import score_forecast
from prevu.prediction.logistic_forecast import LogisticForecast
from prevu.prediction.state_space import StateSpaceForecast
from prevu.simulation.simulator import simulate_people

TRAINING_PEOPLE = simulate_people(80, days=56, seed=1)
UNSEEN_PEOPLE = simulate_people(80, days=56, seed=2)


@pytest.fixture(scope="module")
def forecasts():
    models = {
        "like_today": LikeTodayForecast(),
        "personal_average": PersonalAverageForecast(),
        "logistic": LogisticForecast(),
        "state_space": StateSpaceForecast(max_training_steps=15),
    }
    return {name: model.fit(TRAINING_PEOPLE) for name, model in models.items()}


MODEL_NAMES = ["like_today", "personal_average", "logistic", "state_space"]


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_a_forecast_never_uses_later_logs(forecasts, name):
    history = UNSEEN_PEOPLE[0]
    last_known_day = 29
    changed_logs = history.logs[: last_known_day + 1] + tuple(
        replace(log, flare_level=3, stress=5, uses_lightening_product=True)
        for log in history.logs[last_known_day + 1 :]
    )

    original = forecasts[name].forecast_every_day(history)
    changed = forecasts[name].forecast_every_day(replace(history, logs=changed_logs))

    known_days = slice(0, last_known_day + 1)
    np.testing.assert_allclose(original[known_days], changed[known_days])


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_chance_is_between_zero_and_one(forecasts, name):
    chances = forecasts[name].forecast_every_day(UNSEEN_PEOPLE[0])

    assert chances.shape == (56, 3)
    assert np.all((chances >= 0) & (chances <= 1))


@pytest.mark.parametrize("simple_model", ["like_today", "personal_average"])
def test_the_world_model_beats_simple_forecasts_on_unseen_people(
    forecasts, simple_model
):
    world_model = score_forecast(forecasts["state_space"], UNSEEN_PEOPLE)
    simple = score_forecast(forecasts[simple_model], UNSEEN_PEOPLE)

    assert world_model[3].error() < simple[3].error()


def test_the_world_model_learns_who_flares_before_a_period(forecasts):
    history = next(h for h in UNSEEN_PEOPLE if h.usual_cycle_length is not None)
    first_premenstrual_day = history.usual_cycle_length - 6

    def with_flares(is_flare_day) -> float:
        logs = tuple(
            replace(log, flare_level=3 if is_flare_day(log.cycle_day) else 0)
            for log in history.logs
        )
        strengths = forecasts["state_space"].personal_strengths(
            replace(history, logs=logs)
        )
        return strengths["premenstrual"]

    flares_before_period = with_flares(lambda day: day >= first_premenstrual_day)
    never_flares = with_flares(lambda day: False)

    assert flares_before_period > never_flares
