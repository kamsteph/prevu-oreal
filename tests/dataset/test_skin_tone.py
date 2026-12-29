from prevu.dataset.skin_tone import (
    Reliability,
    SkinToneEstimate,
    ToneBand,
    find_tone_band,
    resolve_skin_tone,
)


def test_same_ratings_are_agreed():
    result = resolve_skin_tone(4, 4)

    assert result == SkinToneEstimate(4, Reliability.AGREED)


def test_gap_within_limit_returns_the_average():
    result = resolve_skin_tone(4, 5)

    assert result == SkinToneEstimate(4.5, Reliability.AGREED)


def test_largest_accepted_gap_is_still_agreed():
    result = resolve_skin_tone(3, 5)

    assert result == SkinToneEstimate(4, Reliability.AGREED)


def test_gap_above_limit_is_disputed():
    result = resolve_skin_tone(3, 6)

    assert result == SkinToneEstimate(None, Reliability.DISPUTED)


def test_single_rating_is_kept():
    result = resolve_skin_tone(6, None)

    assert result == SkinToneEstimate(6, Reliability.SINGLE_RATER)


def test_no_rating_is_unknown():
    result = resolve_skin_tone(None, None)

    assert result == SkinToneEstimate(None, Reliability.UNKNOWN)


def test_tones_between_two_bands_go_to_the_darker_one():
    assert find_tone_band(3) == ToneBand.LIGHT
    assert find_tone_band(3.5) == ToneBand.MEDIUM
    assert find_tone_band(6) == ToneBand.MEDIUM
    assert find_tone_band(6.5) == ToneBand.DARK
