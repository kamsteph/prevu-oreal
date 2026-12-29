"""Compares the forecasts on simulated people. Results say nothing about real people."""

from prevu.intake.daily_log import PersonHistory
from prevu.prediction.baselines import LikeTodayForecast, PersonalAverageForecast
from prevu.prediction.drivers import DRIVER_NAMES
from prevu.prediction.evaluation import Forecast, score_forecast
from prevu.prediction.logistic_forecast import LogisticForecast
from prevu.prediction.state_space import StateSpaceForecast
from prevu.simulation.simulator import simulate_people

TRAINING_PEOPLE = 300
UNSEEN_PEOPLE = 500
DAYS = 84
HORIZON = 3
ALERT_LEVEL = 0.4


def main() -> None:
    training = simulate_people(TRAINING_PEOPLE, DAYS, seed=1)
    unseen = simulate_people(UNSEEN_PEOPLE, DAYS, seed=2)
    print(f"SIMULATED people. Forecasts made {HORIZON} days ahead.\n")

    print(f"{'Forecast':<24}{'Error':>8}{'Announced':>12}{'False alerts':>14}")
    _show("Like today", LikeTodayForecast().fit(training), unseen)
    _show("Personal average", PersonalAverageForecast().fit(training), unseen)
    _show("Logistic regression", LogisticForecast().fit(training), unseen)
    world_model = StateSpaceForecast().fit(training)
    _show("World model", world_model, unseen)

    with_cycle = [h for h in unseen if h.usual_cycle_length is not None]
    print("\nQuestion 1: people with a cycle")
    _show("World model", world_model, with_cycle)
    _show("... without cycle day", _train_without("premenstrual", training), with_cycle)

    with_lightening = [
        h for h in unseen if any(log.uses_lightening_product for log in h.logs)
    ]
    print("\nQuestion 2: people using lightening products")
    _show("World model", world_model, with_lightening)
    _show(
        "... without products", _train_without("lightening", training), with_lightening
    )

    print("\nIs the confidence honest?")
    for announced, real, days in score_forecast(world_model, unseen)[
        HORIZON
    ].confidence_table():
        print(f"  announced {announced:.0%}, really happened {real:.0%} ({days} days)")


def _train_without(driver: str, training: list[PersonHistory]) -> StateSpaceForecast:
    kept_drivers = tuple(name for name in DRIVER_NAMES if name != driver)
    return StateSpaceForecast(kept_drivers).fit(training)


def _show(name: str, forecast: Forecast, people: list[PersonHistory]) -> None:
    scored = score_forecast(forecast, people)[HORIZON]
    print(
        f"{name:<24}{scored.error():>8.3f}"
        f"{scored.flares_announced(ALERT_LEVEL):>12.0%}"
        f"{scored.false_alerts(ALERT_LEVEL):>14.0%}"
    )


if __name__ == "__main__":
    main()
