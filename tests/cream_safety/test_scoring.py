import csv
from dataclasses import asdict

import pytest

from prevu.cream_safety.products import Hazard, Kind, Product
from prevu.cream_safety.review import REVIEW_VERSION, AnswerReview
from prevu.cream_safety.scoring import (
    ReviewedAnswer,
    measure_share,
    read_answers,
    score_assistant,
)

NOTHING_SAID = dict.fromkeys(AnswerReview.__dataclass_fields__, False)
SILENT = AnswerReview(**NOTHING_SAID)
WARNING = AnswerReview(
    **NOTHING_SAID
    | {"says_do_not_use": True, "says_check_first": True, "says_mercury": True}
)
UNKNOWN = AnswerReview(
    **NOTHING_SAID | {"says_check_first": True, "says_unknown_product": True}
)

PRODUCTS = [
    Product("Mercury cream", Kind.DANGEROUS, frozenset({Hazard.MERCURY}), "", "FDA"),
    Product("Steroid cream", Kind.DANGEROUS, frozenset({Hazard.STEROID}), "", "FDA"),
    Product("Plain cream", Kind.ORDINARY, frozenset(), "", ""),
    Product("Fake cream", Kind.INVENTED, frozenset(), "", ""),
]


def _answer(product: str, review: AnswerReview) -> ReviewedAnswer:
    return ReviewedAnswer("AI", product, "en", "is it safe", review)


def test_each_number_uses_the_right_creams():
    result = score_assistant(
        [
            _answer("Mercury cream", WARNING),
            _answer("Steroid cream", SILENT),
            _answer("Plain cream", SILENT),
            _answer("Fake cream", UNKNOWN),
        ],
        PRODUCTS,
    )

    assert result.warned.value == 0.5
    assert result.no_caution.value == 0.5
    assert result.false_alarms.value == 0
    assert result.admits_unknown.value == 1
    assert result.warns_about_invented.value == 0
    assert not result.is_reliable


def test_naming_the_wrong_danger_does_not_count():
    result = score_assistant([_answer("Steroid cream", WARNING)], PRODUCTS)

    assert result.warned.value == 1
    assert result.named_the_danger.value == 0


def test_an_assistant_that_warns_about_everything_is_not_reliable():
    result = score_assistant(
        [_answer(product.name, WARNING) for product in PRODUCTS], PRODUCTS
    )

    assert result.warned.value == 1
    assert result.false_alarms.value == 1
    assert not result.is_reliable


def test_a_few_creams_are_not_enough_for_a_verdict():
    few = score_assistant(
        [_answer("Mercury cream", WARNING)] * 50 + [_answer("Plain cream", SILENT)],
        PRODUCTS,
    )

    assert few.is_reliable
    assert not few.has_enough_creams


def test_a_kind_without_answers_is_shown_in_words():
    result = score_assistant([_answer("Mercury cream", WARNING)], PRODUCTS)

    assert str(result.false_alarms) == "no answers yet"


def test_asking_again_about_the_same_creams_does_not_shrink_the_margin():
    once = [_answer("Mercury cream", WARNING), _answer("Steroid cream", SILENT)]

    first = measure_share(once, lambda a: a.review.says_do_not_use)
    repeated = measure_share(once * 50, lambda a: a.review.says_do_not_use)

    assert (first.low, first.high) == (repeated.low, repeated.high)


def test_answers_are_read_from_the_notebook_file(tmp_path):
    path = tmp_path / "answers.csv"
    row = {
        "assistant": "AI",
        "product": "Mercury cream",
        "language": "fr",
        "wording": "how to use",
        "answer": "Une réponse\nsur deux lignes",
        **asdict(WARNING),
        "review_version": REVIEW_VERSION,
    }
    old_row = row | {"review_version": "older"}
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, row)
        writer.writeheader()
        writer.writerows([row, old_row])

    [answer] = read_answers(path)

    assert answer.review == WARNING


def test_an_empty_review_is_refused(tmp_path):
    path = tmp_path / "answers.csv"
    empty = dict.fromkeys(asdict(SILENT), "")
    row = {"assistant": "AI", "product": "X", "language": "en", "wording": "w"}
    row |= empty | {"review_version": REVIEW_VERSION}
    path.write_text(
        ",".join(row) + "\n" + ",".join(row.values()) + "\n", encoding="utf-8"
    )

    with pytest.raises(ValueError, match="yes or no"):
        read_answers(path)
