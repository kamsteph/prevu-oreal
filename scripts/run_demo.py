"""Shows the messages of five evenings. The example person is invented, by hand.

The forecast itself learns from the real Flaredown logs.
Run: uv run python scripts/run_demo.py path/to/export.csv
"""

import sys
from pathlib import Path

from prevu.dataset.flaredown import read_histories
from prevu.image.skin_color import SkinColor
from prevu.intake.daily_log import DailyLog, PersonHistory
from prevu.pipeline import EveningEntry, EveningPipeline
from prevu.prediction.logistic_forecast import LogisticForecast
from prevu.safety.rules import WarningSign

EXAMPLE_LEVELS = (0, 0, 1, 0, 1, 1, 0, None, 0, 1, 2, 3, 2, 1, 0, 1)
DAYLIGHT_PHOTO = SkinColor(lightness=60, redness=15, yellowness=18)
LAMP_PHOTO = SkinColor(lightness=60, redness=19, yellowness=26)
SWOLLEN = frozenset({WarningSign.SWOLLEN_EYES_OR_LIPS})
EVENINGS = {
    "A calm evening": EveningEntry(DailyLog(flare_level=0)),
    "Skin a little worse": EveningEntry(DailyLog(flare_level=1)),
    "A flare": EveningEntry(DailyLog(flare_level=3)),
    "Photo under a warm lamp": EveningEntry(DailyLog(flare_level=1), photo=LAMP_PHOTO),
    "Swollen eyes": EveningEntry(DailyLog(flare_level=3), SWOLLEN),
}


def main(path: Path) -> None:
    print("Learning from the real Flaredown logs...")
    pipeline = EveningPipeline(LogisticForecast().fit(read_histories(path)))
    logs = tuple(DailyLog(flare_level=level) for level in EXAMPLE_LEVELS)
    history = PersonHistory("example", logs)

    for title, entry in EVENINGS.items():
        result = pipeline.run(history, entry, DAYLIGHT_PHOTO)
        print(f"\n{title}\n  Message: {result.message.text}")
        if result.photo_advice is not None:
            print(f"  Photo:   {result.photo_advice.value}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
