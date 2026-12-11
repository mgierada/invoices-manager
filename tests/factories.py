"""Factories for synthetic test data (no real invoice content)."""

from datetime import date
from decimal import Decimal
from pathlib import Path

import pymupdf

from invoices_manager.models import Document, Extraction, ExtractionMethod, InvoiceData, VatRow

SYNTHETIC_INVOICE_TEXT: str = """Faktura VAT nr FV 7/2026
Data wystawienia: 2026-11-05
Sprzedawca: Testowa Firma Sp. z o.o.
NIP: 526-000-12-46
Nabywca: Anna Kowalska
Lp Nazwa Netto VAT Brutto
1 Farba 100,00 23,00 123,00
Razem do zaplaty: 123,00 PLN"""


def make_invoice(
    buyer: str = "Anna Kowalska",
    number: str = "FV 1/2026",
    gross: str = "123.00",
    rate: str = "23",
) -> InvoiceData:
    """Invoice data with a single VAT row derived from the gross amount."""
    gross_value: Decimal = Decimal(gross)
    factor: Decimal = Decimal(1) + Decimal(rate) / 100 if rate.isdigit() else Decimal(1)
    net: Decimal = (gross_value / factor).quantize(Decimal("0.01"))
    return InvoiceData(
        invoice_number=number,
        issue_date=date(2026, 11, 5),
        seller_name="Testowa Firma",
        seller_nip="5260001246",
        buyer_name=buyer,
        vat_rows=[VatRow(rate=rate, net=net, vat=gross_value - net, gross=gross_value)],
        net_total=net,
        vat_total=gross_value - net,
        gross_total=gross_value,
    )


def make_document(name: str, data: InvoiceData | None, sha256: str | None = None) -> Document:
    """A document with an extraction attached."""
    extraction: Extraction | None = (
        Extraction(method=ExtractionMethod.PDF_TEXT, text="", data=data) if data else None
    )
    return Document(path=Path(name), sha256=sha256 or name, extraction=extraction)


def write_text_pdf(path: Path, text: str) -> None:
    """Create a PDF with a text layer."""
    pdf = pymupdf.open()
    pdf.new_page().insert_text((40, 50), text, fontsize=10)
    pdf.save(path)
