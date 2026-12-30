"""Builds the demo screen: trains the forecast, then writes it into the web page.

Run: uv run python scripts/build_demo.py path/to/export.csv
The page is saved in data/demo/, which stays out of GitHub.
"""

import json
import sys
from pathlib import Path

from prevu.dataset.flaredown import read_histories
from prevu.intake.daily_log import FIRST_FLARE_LEVEL
from prevu.prediction.baselines import PRIOR_DAYS
from prevu.prediction.logistic_forecast import LogisticForecast
from prevu.safety import rules

TEMPLATE = Path("demo/template.html")
PAGE = Path("data/demo/prevu_demo.html")
PLACEHOLDER = "__PREVU_DATA__"


def main(export: Path) -> None:
    forecast = LogisticForecast().fit(read_histories(export))
    page_data = forecast.export() | _export_rules()
    template = TEMPLATE.read_text(encoding="utf-8")
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(
        template.replace(PLACEHOLDER, json.dumps(page_data, ensure_ascii=False)),
        encoding="utf-8",
    )
    print(f"Demo saved in {PAGE}")


def _export_rules() -> dict[str, object]:
    """Give the page the same limits, signs and texts as the safety rules."""
    return {
        "firstFlareLevel": FIRST_FLARE_LEVEL,
        "priorDays": PRIOR_DAYS,
        "earlyEstimateDays": rules.EARLY_ESTIMATE_DAYS,
        "possibleFlare": rules.POSSIBLE_FLARE,
        "likelyFlare": rules.LIKELY_FLARE,
        "warningSigns": [sign.value for sign in rules.WarningSign],
        "emergencySigns": sorted(sign.value for sign in rules.EMERGENCY_SIGNS),
        "productSigns": sorted(sign.value for sign in rules.PRODUCT_SIGNS),
        "texts": {
            "emergency": rules.EMERGENCY_TEXT,
            "medicalCare": rules.MEDICAL_CARE_TEXT,
            "lighteningProduct": rules.LIGHTENING_PRODUCT_TEXT,
            "pharmacist": rules.PHARMACIST_TEXT,
            "firstUse": rules.FIRST_USE_TEXT,
            "earlyEstimate": rules.EARLY_ESTIMATE_TEXT,
        },
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
