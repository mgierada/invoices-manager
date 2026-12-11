"""Layout-independent detection of money amounts and net/VAT/gross triples in invoice text."""

import itertools
import re
from dataclasses import dataclass
from decimal import Decimal

STANDARD_VAT_RATES: dict[str, Decimal] = {
    "23": Decimal("0.23"),
    "8": Decimal("0.08"),
    "5": Decimal("0.05"),
}
TRIPLE_WINDOW: int = 6
SUM_TOLERANCE: Decimal = Decimal("0.01")
MIN_RATE_TOLERANCE: Decimal = Decimal("0.02")
RELATIVE_RATE_TOLERANCE: Decimal = Decimal("0.001")
CENT: Decimal = Decimal("0.01")

# 6 018,52 | 1.234,56 | 1,234.56 | 238.00 | -242,10 ; never part of a date like 12.12.2026
AMOUNT_RE: re.Pattern[str] = re.compile(
    r"(?<![\d.,])(-?(?:\d{1,3}(?:[ .,]\d{3})+|\d+)[.,]\d{2})(?![\d%]|[.,]\d)"
)


@dataclass(frozen=True)
class AmountTriple:
    """A consistent net + VAT = gross combination at a standard VAT rate."""

    rate: str
    net: Decimal
    vat: Decimal
    gross: Decimal


def parse_amount(raw: str) -> Decimal:
    """Parse a Polish or English formatted amount ("6 018,52", "1,234.56") into a Decimal."""
    cleaned: str = raw.replace(" ", "").replace("\u00a0", "")
    decimal_sep: str = cleaned[-3]
    integer_part: str = cleaned[:-3].replace(".", "").replace(",", "")
    if decimal_sep not in ".,":
        raise ValueError(f"Not an amount: {raw!r}")
    return Decimal(f"{integer_part}.{cleaned[-2:]}")


def find_amounts(text: str) -> list[Decimal]:
    """Return all money-looking amounts in reading order."""
    normalized: str = text.replace("\u00a0", " ")
    return [parse_amount(raw=match.group(1)) for match in AMOUNT_RE.finditer(normalized)]


def find_triples(amounts: list[Decimal]) -> list[AmountTriple]:
    """Find unique (net, vat, gross) combinations of nearby amounts matching a VAT rate."""
    found: dict[tuple[str, Decimal, Decimal, Decimal], AmountTriple] = {}
    for start in range(len(amounts)):
        window: list[Decimal] = amounts[start : start + TRIPLE_WINDOW]
        for combo in itertools.combinations(window, 3):
            for net, vat, gross in itertools.permutations(combo):
                triple: AmountTriple | None = match_triple(net=net, vat=vat, gross=gross)
                if triple is not None:
                    found[(triple.rate, triple.net, triple.vat, triple.gross)] = triple
    return list(found.values())


def match_triple(net: Decimal, vat: Decimal, gross: Decimal) -> AmountTriple | None:
    """Return a triple when the amounts are consistent with one of the standard VAT rates."""
    if net == 0 or vat == 0 or not (net > 0) == (vat > 0) == (gross > 0):
        return None
    if abs(net + vat - gross) > SUM_TOLERANCE:
        return None
    tolerance: Decimal = max(MIN_RATE_TOLERANCE, abs(gross) * RELATIVE_RATE_TOLERANCE)
    for rate, factor in STANDARD_VAT_RATES.items():
        if abs(vat - net * factor) <= tolerance:
            return AmountTriple(rate=rate, net=net, vat=vat, gross=gross)
    return None


def best_triples_per_rate(triples: list[AmountTriple]) -> list[AmountTriple]:
    """Pick the largest triple per rate: the VAT summary row is never smaller than a line item."""
    best: dict[str, AmountTriple] = {}
    for triple in triples:
        current: AmountTriple | None = best.get(triple.rate)
        if current is None or abs(triple.gross) > abs(current.gross):
            best[triple.rate] = triple
    return sorted(best.values(), key=lambda t: -int(t.rate))
