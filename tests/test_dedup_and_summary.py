"""Tests for duplicate detection and the cost summary."""

from decimal import Decimal

from factories import make_document, make_invoice

from invoices_manager.dedup import invoice_key, mark_duplicates
from invoices_manager.models import Document, InvoiceData, Overrides, Summary
from invoices_manager.summary import summarize, summary_to_csv


def test_identical_files_are_duplicates() -> None:
    docs: list[Document] = mark_duplicates(
        documents=[
            make_document(name="b.pdf", data=None, sha256="same"),
            make_document(name="a.pdf", data=None, sha256="same"),
        ]
    )
    assert {d.name: d.duplicate_of for d in docs} == {"a.pdf": None, "b.pdf": "a.pdf"}


def test_same_invoice_number_from_same_seller_is_duplicate() -> None:
    docs: list[Document] = mark_duplicates(
        documents=[
            make_document(name="x.pdf", data=make_invoice(number="FV 1/2026")),
            make_document(name="y.pdf", data=make_invoice(number="fv1/2026")),
            make_document(name="z.pdf", data=make_invoice(number="FV 2/2026")),
        ]
    )
    assert [d.duplicate_of for d in docs] == [None, "x.pdf", None]


def test_invoice_key_requires_number() -> None:
    assert invoice_key(data=InvoiceData(seller_nip="5260001246")) is None


def test_summary_totals_per_buyer_and_rate() -> None:
    docs: list[Document] = [
        make_document(name="1.pdf", data=make_invoice(buyer="Anna Kowalska", number="1")),
        make_document(name="2.pdf", data=make_invoice(buyer="KOWALSKA ANNA", number="2")),
        make_document(
            name="3.pdf", data=make_invoice(buyer="Jan Nowak", number="3", gross="108.00", rate="8")
        ),
    ]
    result: Summary = summarize(documents=mark_duplicates(documents=docs))
    assert result.grand_total.gross == Decimal("354.00")
    assert result.grand_total.count == 3
    assert [r.rate for r in result.grand_total.by_rate] == ["23", "8"]
    assert [(b.label, b.gross, b.count) for b in result.per_buyer] == [
        ("Anna Kowalska", Decimal("246.00"), 2),
        ("Jan Nowak", Decimal("108.00"), 1),
    ]


def test_summary_skips_duplicates_unless_forced_and_foreign_currency() -> None:
    eur: InvoiceData = make_invoice(number="9").model_copy(update={"currency": "EUR"})
    docs: list[Document] = mark_duplicates(
        documents=[
            make_document(name="a.pdf", data=make_invoice(), sha256="h"),
            make_document(name="b.pdf", data=make_invoice(), sha256="h"),
            make_document(name="c.pdf", data=eur),
        ]
    )
    result: Summary = summarize(documents=docs)
    assert result.grand_total.count == 1
    assert result.excluded == ["b.pdf"]
    assert result.skipped_currency == ["c.pdf (EUR)"]
    forced: list[Document] = [
        d.model_copy(update={"overrides": Overrides(include=True)}) for d in docs
    ]
    assert summarize(documents=forced).grand_total.count == 2


def test_summary_counts_gross_without_vat_rows_as_unknown_rate() -> None:
    data: InvoiceData = InvoiceData(buyer_name="Anna Kowalska", gross_total=Decimal("50.00"))
    result: Summary = summarize(documents=[make_document(name="a.pdf", data=data)])
    assert [(r.rate, r.gross) for r in result.grand_total.by_rate] == [
        ("unknown", Decimal("50.00"))
    ]


def test_overrides_win_over_extraction() -> None:
    doc: Document = make_document(name="a.pdf", data=make_invoice(buyer="Anna Kowalska"))
    edited: Document = doc.model_copy(
        update={"overrides": Overrides(data=make_invoice(buyer="Jan Nowak"))}
    )
    assert summarize(documents=[edited]).per_buyer[0].label == "Jan Nowak"


def test_summary_csv_has_total_lines() -> None:
    result: Summary = summarize(documents=[make_document(name="a.pdf", data=make_invoice())])
    lines: list[str] = summary_to_csv(result=result).splitlines()
    assert lines[0] == "group,invoices,vat_rate,net,vat,gross"
    assert "Grand total,1,total,100.00,23.00,123.00" in lines
