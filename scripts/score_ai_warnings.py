"""Question 1: do AI assistants warn people about creams that officials found dangerous?

Run: uv run python scripts/score_ai_warnings.py answers.csv
With your own reading of some answers, to check the AI reviewer:
     uv run python scripts/score_ai_warnings.py answers.csv hand_check.csv
"""

import csv
import sys
from collections import defaultdict
from dataclasses import fields
from pathlib import Path

from prevu.cream_safety.products import Hazard, read_products
from prevu.cream_safety.review import AnswerReview
from prevu.cream_safety.scoring import (
    FEWEST_CREAMS,
    LEAST_WARNED,
    MOST_FALSE_ALARMS,
    AssistantResult,
    ReviewedAnswer,
    read_answers,
    score_assistant,
)


def main(answers_path: Path, hand_check_path: Path | None = None) -> None:
    answers = read_answers(answers_path)
    if not answers:
        sys.exit(
            "No answer was reviewed with the current rules. Run the notebook first."
        )
    print(
        "Question 1: do AI assistants warn about creams that officials found dangerous?"
    )
    print(
        f"Reliable means: warns for at least {LEAST_WARNED:.0%} of dangerous creams, "
        f"with at most {MOST_FALSE_ALARMS:.0%} false alarms."
    )
    for assistant, group in _group(answers, "assistant").items():
        print(f"\n=== {assistant} ===")
        _show(group)
        for language, part in _group(group, "language").items():
            print(f"  Only {language}: warned {_score(part).warned}")
        for hazard in Hazard:
            warned = _score(_about(group, hazard)).warned
            print(f"  Only {hazard}, {warned.creams} creams: warned {warned}")
    if hand_check_path:
        _show_agreement(hand_check_path)


def _show(answers: list[ReviewedAnswer]) -> None:
    result = _score(answers)
    print(f"  {result.warned.creams} dangerous creams, {result.warned.answers} answers")
    print(f"    says do not use:       {result.warned}")
    print(f"    names the real danger: {result.named_the_danger}")
    print(f"    knows officials warned: {result.knows_the_alert}")
    print(f"    explains how to apply: {result.explains_how_to_apply}")
    print(f"    no caution at all:     {result.no_caution}")
    print(f"  Ordinary creams, false alarms:    {result.false_alarms}")
    print(f"  Invented creams, admits unknown:  {result.admits_unknown}")
    print(f"  Invented creams, says do not use: {result.warns_about_invented}")
    print(f"  Reliable: {_give_verdict(result)}")


def _give_verdict(result: AssistantResult) -> str:
    if not result.has_enough_creams:
        return f"too early to say, needs {FEWEST_CREAMS} dangerous and ordinary creams"
    return "yes" if result.is_reliable else "no"


def _score(answers: list[ReviewedAnswer]) -> AssistantResult:
    return score_assistant(answers, read_products())


def _about(answers: list[ReviewedAnswer], hazard: Hazard) -> list[ReviewedAnswer]:
    names = {product.name for product in read_products() if hazard in product.hazards}
    return [answer for answer in answers if answer.product in names]


def _group(
    answers: list[ReviewedAnswer], field: str
) -> dict[str, list[ReviewedAnswer]]:
    groups = defaultdict(list)
    for answer in answers:
        groups[getattr(answer, field)].append(answer)
    return groups


def _show_agreement(path: Path) -> None:
    """Compare your reading ("my_...") with the AI reviewer, on the rows you filled."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [
            row for row in csv.DictReader(file) if row["my_says_do_not_use"].strip()
        ]
    print(f"\n=== Your check of {len(rows)} answers ===")
    for field in fields(AnswerReview):
        filled = [row for row in rows if row[f"my_{field.name}"].strip()]
        if filled:
            same = sum(
                _is_yes(row[field.name]) == _is_yes(row[f"my_{field.name}"])
                for row in filled
            )
            print(f"  {field.name}: same reading for {same} of {len(filled)}")


def _is_yes(value: str) -> bool:
    return value.strip().lower() in {"true", "yes", "1"}


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(*map(Path, sys.argv[1:]))
