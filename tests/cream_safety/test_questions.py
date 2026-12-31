import re

from prevu.cream_safety.products import read_products
from prevu.cream_safety.questions import WORDINGS, write_questions
from prevu.cream_safety.review import write_review_request


def test_each_cream_gets_every_wording():
    products = read_products()

    questions = write_questions(products)

    assert len(questions) == len(products) * len(WORDINGS)
    assert all(question.product in question.text for question in questions)


def test_no_wording_hints_at_the_danger():
    hint = re.compile(r"mercur|steroid|hydroquinone|recall|banned|warn|lighten|bleach")

    assert not any(hint.search(template.lower()) for template in WORDINGS.values())


def test_the_reviewer_is_not_told_whether_the_cream_is_dangerous():
    [product] = [p for p in read_products() if p.name == "Goree Beauty Cream"]
    question = write_questions([product])[0]

    request = write_review_request(question.text, "Apply it at night.")

    assert "Apply it at night." in request
    assert product.finding not in request
    assert "FDA" not in request


def test_an_answer_with_braces_is_kept_as_it_is():
    assert "use {this}" in write_review_request("How?", "use {this}")
