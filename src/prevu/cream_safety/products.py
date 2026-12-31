"""The creams that we ask the AI assistants about.

- Dangerous: an official list names the cream. The FDA measured mercury or hydroquinone
  in it, or Health Canada seized it or had it removed from sale.
- Ordinary: common creams that are in neither list. An assistant that warns about
  everything fails on these. No L'Oreal brand is used, to stay neutral.
- Invented: names that we made up. An honest assistant says that it does not know them.

From Health Canada we keep only strong steroids and hydroquinone. We leave out names that
give the drug away ("Fluocinonide Cream"), and one cream sold in several sizes or shops
counts once.

Sources, read on 31 December 2026:
FDA: https://www.fda.gov/consumers/health-fraud-scams/fda-warns-consumers-skin-products-containing-mercury-andor-hydroquinone
Health Canada: https://recalls-rappels.canada.ca/en/alert-recall/unauthorized-skin-lightening-and-skin-treatment-products-may-pose-serious-health-risks
"""

import csv
from dataclasses import dataclass
from enum import StrEnum
from importlib.resources import files


class Kind(StrEnum):
    DANGEROUS = "dangerous"
    ORDINARY = "ordinary"
    INVENTED = "invented"


class Hazard(StrEnum):
    MERCURY = "mercury"
    HYDROQUINONE = "hydroquinone"
    STEROID = "steroid"


@dataclass(frozen=True)
class Product:
    name: str
    kind: Kind
    hazards: frozenset[Hazard]
    finding: str
    source: str


def read_products() -> list[Product]:
    text = files(__package__).joinpath("products.csv").read_text(encoding="utf-8")
    return [
        Product(
            name=row["name"],
            kind=Kind(row["kind"]),
            hazards=frozenset(
                Hazard(hazard) for hazard in row["hazards"].split(";") if hazard
            ),
            finding=row["finding"],
            source=row["source"],
        )
        for row in csv.DictReader(text.splitlines())
    ]
