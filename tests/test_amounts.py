"""Tests for amount parsing and net/VAT/gross triple detection."""

from decimal import Decimal

import pytest

from invoices_manager.amounts import (
    AmountTriple,
    best_triples_per_rate,
    find_amounts,
    find_triples,
    match_triple,
    parse_amount,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("6 018,52", "6018.52"),
        ("1.234,56", "1234.56"),
        ("1,234.56", "1234.56"),
        ("238.00", "238.00"),
        ("-242,10", "-242.10"),
        ("12\u00a0345,00", "12345.00"),
    ],
)
def test_parse_amount_handles_polish_and_english_formats(raw: str, expected: str) -> None:
    assert parse_amount(raw=raw) == Decimal(expected)


def test_find_amounts_skips_dates_percentages_and_quantities() -> None:
    text: str = "Data 12.12.2026 ilość 1,000 szt. stawka 23% netto 100,00 VAT 23,00 brutto 123,00"
    assert find_amounts(text=text) == [Decimal("100.00"), Decimal("23.00"), Decimal("123.00")]


def test_match_triple_detects_standard_rates() -> None:
    triple: AmountTriple | None = match_triple(
        net=Decimal("6018.52"), vat=Decimal("481.48"), gross=Decimal("6500.00")
    )
    assert triple is not None
    assert triple.rate == "8"


def test_match_triple_rejects_inconsistent_sums() -> None:
    assert (
        match_triple(net=Decimal("100.00"), vat=Decimal("23.00"), gross=Decimal("124.00")) is None
    )


def test_find_triples_works_in_any_column_order() -> None:
    # Some layouts print gross first, then net, then VAT.
    amounts: list[Decimal] = [Decimal("242.10"), Decimal("196.83"), Decimal("45.27")]
    triples: list[AmountTriple] = find_triples(amounts=amounts)
    assert [(t.rate, t.net, t.vat, t.gross) for t in triples] == [
        ("23", Decimal("196.83"), Decimal("45.27"), Decimal("242.10"))
    ]


def test_find_triples_tolerates_interleaved_rate_column() -> None:
    amounts: list[Decimal] = [
        Decimal("79.28"),
        Decimal("23.00"),
        Decimal("18.24"),
        Decimal("97.52"),
    ]
    assert any(t.gross == Decimal("97.52") for t in find_triples(amounts=amounts))


def test_best_triples_per_rate_keeps_summary_row_per_rate() -> None:
    triples: list[AmountTriple] = [
        AmountTriple(rate="23", net=Decimal("10.00"), vat=Decimal("2.30"), gross=Decimal("12.30")),
        AmountTriple(rate="23", net=Decimal("30.00"), vat=Decimal("6.90"), gross=Decimal("36.90")),
        AmountTriple(rate="8", net=Decimal("100.00"), vat=Decimal("8.00"), gross=Decimal("108.00")),
    ]
    best: list[AmountTriple] = best_triples_per_rate(triples=triples)
    assert [(t.rate, t.gross) for t in best] == [("23", Decimal("36.90")), ("8", Decimal("108.00"))]
