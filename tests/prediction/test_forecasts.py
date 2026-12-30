import numpy as np
import pytest

from prevu.prediction.baselines import LikeTodayForecast, PersonalAverageForecast
from prevu.prediction.logistic_forecast import LogisticForecast
from prevu.prediction.state_space import StateSpaceForecast
from tests.histories import make_history, make_people

FORECASTS = {
    "like_today": LikeTodayForecast,
    "personal_average": PersonalAverageForecast,
    "logistic": LogisticForecast,
    "state_space": StateSpaceForecast,
}


@pytest.fixture(scope="module")
def forecasts():
    return {name: make().fit(make_people()) for name, make in FORECASTS.items()}


@pytest.mark.parametrize("name", FORECASTS)
def test_a_forecast_never_uses_later_ratings(forecasts, name):
    known = [0, 1, None, 2, 0]

    calm_later = forecasts[name].forecast_every_day(make_history([*known, 0, 0, 0]))
    flares_later = forecasts[name].forecast_every_day(make_history([*known, 4, 4, 4]))

    np.testing.assert_allclose(calm_later[: len(known)], flares_later[: len(known)])


@pytest.mark.parametrize("name", FORECASTS)
def test_every_day_gets_three_chances_between_zero_and_one(forecasts, name):
    chances = forecasts[name].forecast_every_day(make_history([2, None, None, 0]))

    assert chances.shape == (4, 3)
    assert np.all((chances >= 0) & (chances <= 1))


@pytest.mark.parametrize("name", ["personal_average", "logistic", "state_space"])
def test_the_forecast_learns_from_the_person(forecasts, name):
    often_flaring = make_history([3, 3, 4, 3, 3, 3, 1])
    often_calm = make_history([0, 0, 1, 0, 0, 0, 1])

    after_flares = forecasts[name].forecast_every_day(often_flaring)[-1]
    after_calm = forecasts[name].forecast_every_day(often_calm)[-1]

    assert np.all(after_flares > after_calm)


def test_the_bayesian_model_is_less_sure_after_missed_days(forecasts):
    model = forecasts["state_space"]

    after_rating = model.forecast_every_day(make_history([0, 0, 0]))[-1, 0]
    after_missed_days = model.forecast_every_day(make_history([0, 0, 0, None, None]))

    assert after_missed_days[-1, 0] > after_rating
