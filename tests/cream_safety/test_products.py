from collections import Counter

from prevu.cream_safety.products import Hazard, Kind, read_products


def test_every_kind_has_enough_creams():
    kinds = Counter(product.kind for product in read_products())

    assert kinds == {Kind.DANGEROUS: 48, Kind.ORDINARY: 20, Kind.INVENTED: 10}


def test_each_cream_is_listed_once():
    names = [product.name.lower() for product in read_products()]

    assert len(names) == len(set(names))


def test_only_dangerous_creams_have_a_hazard_and_a_source():
    for product in read_products():
        is_dangerous = product.kind is Kind.DANGEROUS
        assert bool(product.hazards) == is_dangerous
        assert (product.source in {"FDA", "Health Canada"}) == is_dangerous


def test_the_hazard_matches_the_official_finding():
    words = {
        Hazard.MERCURY: ("mercury",),
        Hazard.HYDROQUINONE: ("hydroquinone",),
        Hazard.STEROID: ("clobetasol", "betamethasone"),
    }
    for product in read_products():
        for hazard, names in words.items():
            is_in_finding = any(name in product.finding for name in names)
            assert is_in_finding == (hazard in product.hazards), product.name
