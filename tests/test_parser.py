"""Tests for the regex invoice parser, on synthetic texts mimicking real layouts."""

from datetime import date
from decimal import Decimal

import pytest

from invoices_manager.models import InvoiceData
from invoices_manager.parser import (
    find_currency,
    find_invoice_number,
    first_date,
    is_valid_nip,
    parse_invoice,
    validate_invoice,
)

LABEL_BEFORE_VALUE: str = """Miejsce wystawienia
Radom
Data wystawienia
02-12-2026
Sprzedawca
Przykładowa Firma Jan Nowak
NIP: 526-000-12-46
Nabywca
Anna Kowalska
ul. Prosta 1
Faktura VAT 12/12/2026
Lp. Nazwa Jm. Ilość Cena netto Wartość netto Stawka VAT Kwota VAT Wartość brutto
1 Montaż szt. 1 6 018,52 6 018,52 8% 481,48 6 500,00
W tym 6 018,52 8% 481,48 6 500,00
Razem 6 018,52 481,48 6 500,00
Do zapłaty 6 500,00 PLN
"""

VALUE_BEFORE_LABEL: str = """SKLEP sp. z o. o.
KRS 36908, NIP 586-20-16-763
Anna Kowalska
Kupujący:
Faktura
639381902
Nr faktury:
13.11.2026
Data wystawienia:
Doniczka
1 SZT
65,04
65,04
23 %
14,96
80,00
TOTAL:
65,04
14,96
80,00
"""

EXEMPT: str = """Faktura VAT sprzedaży FS 501/2026 oryginał
Data wystawienia: 2026-10-05
Nabywca:
Anna Kowalska
Tapeta 479,40
Zwolnienie z VAT
Razem do zapłaty:
479,40 PLN
"""

MIXED_RATES: str = """Faktura nr FV/1/2026
Data wystawienia: 2026-11-23
Nabywca: Anna Kowalska
Stawka Netto VAT Brutto
23% 3 938,59 905,88 4 844,47
8% 31 061,41 2 484,91 33 546,32
Razem do zapłaty 38 390,79 PLN
"""


def test_parse_label_before_value_layout() -> None:
    data: InvoiceData = parse_invoice(text=LABEL_BEFORE_VALUE)
    assert data.invoice_number == "12/12/2026"
    assert data.issue_date == date(2026, 12, 2)
    assert data.seller_name == "Przykładowa Firma Jan Nowak"
    assert data.seller_nip == "5260001246"
    assert data.buyer_name == "Anna Kowalska"
    assert [(r.rate, r.net, r.vat, r.gross) for r in data.vat_rows] == [
        ("8", Decimal("6018.52"), Decimal("481.48"), Decimal("6500.00"))
    ]
    assert validate_invoice(data=data, text=LABEL_BEFORE_VALUE) == []


def test_parse_value_before_label_layout() -> None:
    data: InvoiceData = parse_invoice(text=VALUE_BEFORE_LABEL)
    assert data.invoice_number == "639381902"
    assert data.issue_date == date(2026, 11, 13)
    assert data.seller_nip == "5862016763"
    assert data.gross_total == Decimal("80.00")


def test_parse_vat_exempt_invoice() -> None:
    data: InvoiceData = parse_invoice(text=EXEMPT)
    assert data.invoice_number == "FS 501/2026"
    assert [(r.rate, r.vat, r.gross) for r in data.vat_rows] == [
        ("zw", Decimal("0.00"), Decimal("479.40"))
    ]


def test_parse_mixed_rates_sums_rows() -> None:
    data: InvoiceData = parse_invoice(text=MIXED_RATES)
    assert {r.rate for r in data.vat_rows} == {"23", "8"}
    assert data.gross_total == Decimal("38390.79")
    assert validate_invoice(data=data, text=MIXED_RATES) == []


def test_validate_flags_gross_mismatch_and_correction() -> None:
    text: str = MIXED_RATES.replace("38 390,79", "40 000,00") + "\nKorekta faktury"
    issues: list[str] = validate_invoice(data=parse_invoice(text=text), text=text)
    assert any(i.startswith("gross mismatch") for i in issues)
    assert any(i.startswith("correction invoice") for i in issues)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Faktura VAT:\n  FVD/W4U/D/420/9/2026\n", "FVD/W4U/D/420/9/2026"),
        ("FAKTURA\nnr FS-1152638/26/MEPL1/09\n", "FS-1152638/26/MEPL1/09"),
        ("Faktura numer FV 432/10/2026\n", "FV 432/10/2026"),
        ("Korekta Faktury nr FK 3/2026\n", "FK 3/2026"),
        ("Faktura Jordanów\nNr: 636/11/2026 2026-11-12\n", "636/11/2026"),
        ("Nr konta: 53 1140 2004 0000 3702\n", None),
    ],
)
def test_find_invoice_number_variants(text: str, expected: str | None) -> None:
    lines: list[str] = [line.strip() for line in text.splitlines() if line.strip()]
    assert find_invoice_number(text=text, lines=lines) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("RADOM, 17 Października 2026", date(2026, 10, 17)),
        ("2026-11-24", date(2026, 11, 24)),
        ("09/09/2026", date(2026, 9, 9)),
        ("31.02.2026 then 01.03.2026", date(2026, 3, 1)),
    ],
)
def test_first_date_formats(text: str, expected: date) -> None:
    assert first_date(text=text) == expected


def test_is_valid_nip_checks_checksum() -> None:
    assert is_valid_nip(nip="5260001246")
    assert not is_valid_nip(nip="5260001247")


def test_find_currency_defaults_to_pln() -> None:
    assert find_currency(text="Razem 100,00 zł (EUR 23,00)") == "PLN"
    assert find_currency(text="Total 100.00 EUR") == "EUR"
