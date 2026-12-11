"""End-to-end tests of the service layer on a temporary data directory."""

import shutil
from decimal import Decimal
from pathlib import Path

import pytest
from factories import SYNTHETIC_INVOICE_TEXT, make_invoice, write_text_pdf

from invoices_manager import service
from invoices_manager.config import Settings
from invoices_manager.models import Document, Summary, VlmVerification
from invoices_manager.store import save_verification


def test_extract_then_summarize(settings: Settings) -> None:
    write_text_pdf(path=settings.data_dir / "a.pdf", text=SYNTHETIC_INVOICE_TEXT)
    docs: list[Document] = service.extract_all(settings=settings)
    data = docs[0].data
    assert data is not None
    assert data.invoice_number == "FV 7/2026"
    assert data.buyer_name == "Anna Kowalska"
    assert data.gross_total == Decimal("123.00")
    summary: Summary = service.build_summary(settings=settings)
    assert summary.grand_total.gross == Decimal("123.00")


def test_identical_copy_is_excluded(settings: Settings) -> None:
    write_text_pdf(path=settings.data_dir / "a.pdf", text=SYNTHETIC_INVOICE_TEXT)
    shutil.copy(settings.data_dir / "a.pdf", settings.data_dir / "a copy.pdf")
    service.extract_all(settings=settings)
    summary: Summary = service.build_summary(settings=settings)
    assert summary.grand_total.count == 1
    assert len(summary.excluded) == 1


def test_overrides_survive_forced_reextraction(settings: Settings) -> None:
    write_text_pdf(path=settings.data_dir / "a.pdf", text=SYNTHETIC_INVOICE_TEXT)
    doc: Document = service.extract_all(settings=settings)[0]
    service.update_overrides(settings=settings, document=doc, data=make_invoice(buyer="Jan Nowak"))
    reextracted: Document = service.extract_all(settings=settings, force=True)[0]
    assert reextracted.data is not None
    assert reextracted.data.buyer_name == "Jan Nowak"
    service.update_overrides(settings=settings, document=reextracted, clear_data=True)
    reset: Document = service.scan_documents(settings=settings)[0]
    assert reset.data is not None
    assert reset.data.buyer_name == "Anna Kowalska"


def test_accept_verification_stores_vlm_data_as_override(settings: Settings) -> None:
    write_text_pdf(path=settings.data_dir / "a.pdf", text=SYNTHETIC_INVOICE_TEXT)
    doc: Document = service.extract_all(settings=settings)[0]
    verification: VlmVerification = VlmVerification(
        provider="anthropic", model="m", data=make_invoice(buyer="Jan Nowak")
    )
    save_verification(cache_dir=settings.cache_dir, sha256=doc.sha256, verification=verification)
    service.accept_verification(
        settings=settings, document=service.scan_documents(settings=settings)[0]
    )
    accepted: Document = service.scan_documents(settings=settings)[0]
    assert accepted.data is not None
    assert accepted.data.buyer_name == "Jan Nowak"
    assert accepted.issues == []


def test_accept_without_verification_fails(settings: Settings) -> None:
    write_text_pdf(path=settings.data_dir / "a.pdf", text=SYNTHETIC_INVOICE_TEXT)
    doc: Document = service.extract_all(settings=settings)[0]
    with pytest.raises(ValueError, match="not been verified"):
        service.accept_verification(settings=settings, document=doc)


def test_unsupported_files_are_ignored(settings: Settings) -> None:
    Path(settings.data_dir / "notes.txt").write_text("x")
    assert service.scan_documents(settings=settings) == []
