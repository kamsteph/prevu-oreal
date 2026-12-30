"""Question 4a: how many photos of a new skin tone does a model need?

The classifier says "eczema or dermatitis" or "another skin problem". It only measures
the gap between skin tones, and it never goes into the app.

Every step adds the same number of cases twice: once from medium skin, and once from
light skin. The difference shows what the new tone brings, beyond having more photos.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from prevu.image.described_cases import DescribedCases

ADDED_CASES = (0, 25, 50, 100, 200)
DRAWS = 20
RESAMPLINGS = 500
# Strong enough to stop 768 numbers from memorising about 1,000 cases.
REGULARIZATION = 0.01


@dataclass(frozen=True)
class Score:
    """1 is perfect and 0.5 is a coin toss, with the 95% margin."""

    value: float
    low: float
    high: float

    def __str__(self) -> str:
        return f"{self.value:.2f} ({self.low:.2f} to {self.high:.2f})"


def make_classifier():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=REGULARIZATION, max_iter=2000, class_weight="balanced"),
    )


OTHER_CLASSIFIERS = {
    "Support vector machine": lambda: make_pipeline(
        StandardScaler(), SVC(C=1.0, class_weight="balanced")
    ),
    "Small neural network": lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier((64,), alpha=10.0, early_stopping=True, random_state=0),
    ),
    "Boosted trees": lambda: HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, random_state=0
    ),
}


def run_tone_test(cases: DescribedCases) -> None:
    light = cases.keep(cases.band == "light")
    medium = cases.keep(cases.band == "medium")
    dark = cases.keep(cases.band == "dark")
    print(f"{len(light)} light, {len(medium)} medium and {len(dark)} dark cases")

    print("\nIs a simple classifier enough? Light and medium skin together")
    everyone = light.join(medium)
    print(f"  {'Logistic regression':<24}{score_folds(everyone, make_classifier)}")
    for name, make_other in OTHER_CLASSIFIERS.items():
        print(f"  {name:<24}{score_folds(everyone, make_other)}")

    print("\nTrained on light skin only")
    trained_on_light = train(light)
    print(f"  tested on light skin   {score_folds(light, make_classifier)}")
    print(
        f"  tested on medium skin  {score_chances(medium, [_ask(trained_on_light, medium)])}"
    )
    print(
        f"  tested on dark skin    {score_chances(dark, [_ask(trained_on_light, dark)])}"
    )

    print("\nTested on medium skin, after adding cases")
    print(f"{'Added':<8}{'Medium skin added':>24}{'Light skin added':>24}")
    for step in measure_learning_curve(light, medium):
        print(f"{step.added:<8}{step.with_medium!s:>24}{step.with_light!s:>24}")


@dataclass(frozen=True)
class Step:
    added: int
    with_medium: Score
    with_light: Score


def measure_learning_curve(light: DescribedCases, medium: DescribedCases) -> list[Step]:
    """Score medium skin after adding more and more cases of each tone."""
    return [
        Step(
            added,
            score_chances(medium, _chances_after_adding(light, medium, added, True)),
            score_chances(medium, _chances_after_adding(light, medium, added, False)),
        )
        for added in ADDED_CASES
    ]


def _chances_after_adding(
    light: DescribedCases, medium: DescribedCases, added: int, add_medium: bool
) -> list[np.ndarray]:
    """Repeat the training with different random cases. Never train on a test case."""
    draws = []
    for seed in range(DRAWS):
        draw = np.random.default_rng(seed)
        chances = np.zeros(len(medium))
        for fold in np.unique(medium.fold):
            light_order = draw.permutation(np.flatnonzero(light.fold != fold))
            medium_order = draw.permutation(np.flatnonzero(medium.fold != fold))
            start = len(light_order) - max(ADDED_CASES)
            training = light.keep(light_order[:start])
            if add_medium:
                extra = medium.keep(medium_order[:added])
            else:
                extra = light.keep(light_order[start : start + added])
            tested = medium.fold == fold
            classifier = train(training.join(extra))
            chances[tested] = _ask(classifier, medium.keep(tested))
        draws.append(chances)
    return draws


def train(cases: DescribedCases):
    return make_classifier().fit(cases.numbers, cases.is_eczema)


def score_folds(cases: DescribedCases, make_model) -> Score:
    """Test each fold with a model that learned from the four others."""
    chances = np.zeros(len(cases))
    for fold in np.unique(cases.fold):
        tested = cases.fold == fold
        training = cases.keep(~tested)
        model = make_model().fit(training.numbers, training.is_eczema)
        chances[tested] = _ask(model, cases.keep(tested))
    return score_chances(cases, [chances])


def score_chances(cases: DescribedCases, draws: list[np.ndarray]) -> Score:
    """Average the score over the draws. The margin comes from drawing cases again."""
    answers = cases.is_eczema

    def average(chosen: np.ndarray) -> float:
        return float(
            np.mean([roc_auc_score(answers[chosen], draw[chosen]) for draw in draws])
        )

    random = np.random.default_rng(0)
    resampled = []
    while len(resampled) < RESAMPLINGS:
        chosen = random.integers(0, len(answers), len(answers))
        if answers[chosen].any() and not answers[chosen].all():
            resampled.append(average(chosen))
    low, high = np.percentile(resampled, [2.5, 97.5])
    return Score(average(np.arange(len(answers))), float(low), float(high))


def _ask(model, cases: DescribedCases) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(cases.numbers)
    return model.predict_proba(cases.numbers)[:, 1]
