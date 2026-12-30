"""Answers questions 1b and 5 with the real Flaredown logs.

Question 5:  how many days of logs before the forecast helps?
Question 1b: does the cycle improve the forecast?

Run: uv run python scripts/answer_log_questions.py path/to/export.csv
"""

import sys
from functools import partial
from pathlib import Path

import numpy as np

from prevu.dataset.flaredown import ACNE, read_histories
from prevu.intake.daily_log import PersonHistory
from prevu.prediction.baselines import LikeTodayForecast
from prevu.prediction.evaluation import (
    ScoredDays,
    error_gain,
    score_on_unseen_people,
)
from prevu.prediction.logistic_forecast import LogisticForecast

DAYS_AHEAD = 3
# First and last number of days already rated when the forecast is made.
LOG_LENGTHS = ((1, 2), (3, 6), (7, 13), (14, 27), (28, 55), (56, 10_000))


def main(path: Path) -> None:
    histories = read_histories(path)
    forecast = score_on_unseen_people(LogisticForecast, histories)[DAYS_AHEAD]
    like_today = score_on_unseen_people(LikeTodayForecast, histories)[DAYS_AHEAD]
    _show_days_needed(forecast, like_today)

    print("\nQuestion 1b: does the cycle improve the forecast?")
    print("Only people who logged a period are scored.")
    _show_cycle_gain("Any skin problem", histories, forecast)
    acne = read_histories(path, ACNE)
    _show_cycle_gain(
        "Acne only", acne, score_on_unseen_people(LogisticForecast, acne)[DAYS_AHEAD]
    )


def _show_days_needed(forecast: ScoredDays, like_today: ScoredDays) -> None:
    print(f"Question 5: error {DAYS_AHEAD} days ahead, by days already rated")
    print(
        f"{'Days':<8}{'Forecasts':>10}{'People':>8}{'Like today':>12}{'PREVU':>8}"
        f"{'Gain':>8}{'95% margin':>20}"
    )
    for first, last in LOG_LENGTHS:
        chosen = (forecast.days_rated >= first) & (forecast.days_rated <= last)
        ours, simple = forecast.keep(chosen), like_today.keep(chosen)
        gain, low, high = error_gain(ours, simple)
        label = f"{first}-{last}" if last < LOG_LENGTHS[-1][1] else f"{first}+"
        print(
            f"{label:<8}{chosen.sum():>10}{len(np.unique(ours.people)):>8}"
            f"{simple.error():>12.3f}{ours.error():>8.3f}{gain:>8.3f}"
            f"{f'{low:+.3f} to {high:+.3f}':>20}"
        )


def _show_cycle_gain(
    name: str, histories: list[PersonHistory], without_cycle: ScoredDays
) -> None:
    with_cycle = score_on_unseen_people(
        partial(LogisticForecast, include_cycle=True), histories
    )[DAYS_AHEAD]
    logs_periods = np.array(
        [any(log.has_period for log in history.logs) for history in histories]
    )
    chosen = logs_periods[without_cycle.people]
    ours, simple = with_cycle.keep(chosen), without_cycle.keep(chosen)
    gain, low, high = error_gain(ours, simple)
    print(
        f"  {name}: {len(np.unique(ours.people))} people, {chosen.sum()} forecasts, "
        f"error {simple.error():.4f} without and {ours.error():.4f} with the cycle"
    )
    print(f"    gain {gain:+.4f}, 95% margin {low:+.4f} to {high:+.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
