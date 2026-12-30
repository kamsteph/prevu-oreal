"""Answers the forecast questions with the real Flaredown logs.

Run: uv run python scripts/compare_forecasts.py path/to/export.csv
"""

import sys
from pathlib import Path

from prevu.dataset.flaredown import ACNE, read_histories
from prevu.intake.daily_log import PersonHistory
from prevu.prediction.baselines import LikeTodayForecast, PersonalAverageForecast
from prevu.prediction.boosted_forecast import BoostedForecast
from prevu.prediction.evaluation import (
    ScoredDays,
    error_gain,
    score_on_unseen_people,
)
from prevu.prediction.logistic_forecast import LogisticForecast
from prevu.prediction.ordered_state_space import OrderedStateSpaceForecast
from prevu.prediction.period_effect import measure_period_effect
from prevu.prediction.state_space import StateSpaceForecast

DAYS_AHEAD = 3
ALERT_LEVEL = 0.5
CALM_ALERT_LEVEL = 0.4
FORECASTS = {
    "Like today": LikeTodayForecast,
    "Personal average": PersonalAverageForecast,
    "Today and average": LogisticForecast,
    "Bayesian model": StateSpaceForecast,
    "Boosted trees": BoostedForecast,
    "Bayesian + logistic": OrderedStateSpaceForecast,
}


def main(path: Path) -> None:
    histories = read_histories(path)
    ratings = sum(log.is_rated for history in histories for log in history.logs)
    print(f"{len(histories)} people with a skin problem, {ratings} rated days")

    scores = {}
    for name, make_forecast in FORECASTS.items():
        print(f"Testing: {name}...")
        scores[name] = score_on_unseen_people(make_forecast, histories)[DAYS_AHEAD]
    _show_scores(scores)
    _show_gain("Today and average", "Like today", scores)
    for challenger in ("Bayesian model", "Boosted trees", "Bayesian + logistic"):
        _show_gain(challenger, "Today and average", scores)

    print("\nQuestion 1: flare days in the week before a period")
    _show_period_effect("Any skin problem", histories)
    _show_period_effect("Acne only", read_histories(path, ACNE))


def _show_scores(scores: dict[str, ScoredDays]) -> None:
    any_score = scores["Like today"]
    print(
        f"\n{DAYS_AHEAD} days ahead: {len(any_score.flares)} forecasts, "
        f"{len(set(any_score.people))} people"
    )
    print(
        f"{'Forecast':<22}{'Error':>8}{'Announced':>11}{'False alerts':>14}"
        f"{'Announced from calm':>21}{'False':>7}"
    )
    for name, scored in scores.items():
        calm = scored.from_calm_days()
        print(
            f"{name:<22}{scored.error():>8.4f}"
            f"{scored.flares_announced(ALERT_LEVEL):>11.0%}"
            f"{scored.false_alerts(ALERT_LEVEL):>14.0%}"
            f"{calm.flares_announced(CALM_ALERT_LEVEL):>21.0%}"
            f"{calm.false_alerts(CALM_ALERT_LEVEL):>7.0%}"
        )
    for name in ("Today and average", "Bayesian model"):
        print(f"\nIs the confidence honest? {name}")
        for announced, real, days in scores[name].confidence_table():
            print(f"  announced {announced:.0%}, really {real:.0%} ({days} days)")


def _show_gain(better: str, worse: str, scores: dict[str, ScoredDays]) -> None:
    gain, low, high = error_gain(scores[better], scores[worse])
    print(f"\n{better} against {worse}: error drops by {gain:.4f}")
    print(f"  95% margin: {low:.4f} to {high:.4f}")


def _show_period_effect(name: str, histories: list[PersonHistory]) -> None:
    effect = measure_period_effect(histories)
    print(
        f"  {name}: {100 * effect.change:+.0f} points for {effect.people} people, "
        f"95% margin {100 * effect.low:+.0f} to {100 * effect.high:+.0f}"
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
