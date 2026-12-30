"""Follows one SIMULATED person around a new flare, then shows two special evenings.

The evenings are chosen because a flare starts there, not because the forecast is good.
"""

from dataclasses import replace

from prevu.image.skin_color import SkinColor
from prevu.intake.daily_log import PersonHistory
from prevu.pipeline import EveningEntry, EveningPipeline, EveningResult
from prevu.prediction.drivers import HORIZONS
from prevu.prediction.state_space import StateSpaceForecast
from prevu.safety.rules import WarningSign
from prevu.simulation.simulator import simulate_people

TRAINING_PEOPLE = 300
DAYS = 84
LEARNING_DAYS = 40
CALM_DAYS = 4
EVENINGS_AFTER = 4
DAYLIGHT_PHOTO = SkinColor(lightness=60, redness=15, yellowness=18)
LAMP_PHOTO = SkinColor(lightness=60, redness=19, yellowness=26)


def main() -> None:
    print("Training the world model on simulated people...")
    world_model = StateSpaceForecast().fit(
        simulate_people(TRAINING_PEOPLE, DAYS, seed=1)
    )
    pipeline = EveningPipeline(world_model)
    person = simulate_people(1, DAYS, seed=2)[0]

    print(f"\nSIMULATED person {person.person_id}")
    flare_day = _find_new_flare(person)
    first_day = flare_day - CALM_DAYS
    for day in range(first_day, flare_day + EVENINGS_AFTER):
        result = pipeline.run(_before(person, day), EveningEntry(person.logs[day]))
        _show_evening(person, day, result)

    before, tonight = _before(person, first_day), person.logs[first_day]
    print("\nSame first evening, with a photo taken under a warm lamp")
    lamp = EveningEntry(tonight, photo=LAMP_PHOTO)
    result = pipeline.run(before, lamp, DAYLIGHT_PHOTO)
    print(f"  Message: {result.message.text}")
    print(f"  Photo:   {result.photo_advice.value}")

    print("\nSame first evening, with swollen eyes")
    swollen = EveningEntry(tonight, frozenset({WarningSign.SWOLLEN_EYES_OR_LIPS}))
    print(f"  Message: {pipeline.run(before, swollen).message.text}")


def _find_new_flare(person: PersonHistory) -> int:
    """Find the first flare that follows several calm days, once the model knows them."""
    for day in range(LEARNING_DAYS, len(person.logs)):
        earlier = person.logs[day - CALM_DAYS : day]
        if person.logs[day].is_flare and not any(log.is_flare for log in earlier):
            return day
    raise ValueError(f"No new flare after day {LEARNING_DAYS}")


def _before(person: PersonHistory, day: int) -> PersonHistory:
    """Keep only what the app knew before that evening."""
    return replace(person, logs=person.logs[:day])


def _show_evening(person: PersonHistory, day: int, result: EveningResult) -> None:
    next_logs = person.logs[day + 1 : day + 1 + len(HORIZONS)]
    truth = ", ".join("flare" if log.is_flare else "calm" for log in next_logs)
    print(f"\nEvening {day + 1}, reported flare level {person.logs[day].flare_level}")
    print(f"  Message: {result.message.text}")
    print(f"  What happened next: {truth}")


if __name__ == "__main__":
    main()
