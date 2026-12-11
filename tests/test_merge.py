"""Tests for merging several files into one invoice and re-running OCR."""

from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import pytest
from factories import write_text_pdf

from invoices_manager import service
from invoices_manager.config import Settings
from invoices_manager.models import Document, ExtractionMethod, OcrOptions, Summary

FIRST_PART: str = """Faktura VAT nr FV 9/2026
Data wystawienia: 2026-11-05
Sprzedawca: Testowa Firma Sp. z o.o.
NIP: 526-000-12-46
Nabywca: Anna Kowalska
1 Farba 100,00 23,00 123,00"""
SECOND_PART: str = """Ciąg dalszy dokumentu
Razem 100,00 23,00 123,00
Do zapłaty: 123,00 PLN"""


@pytest.fixture
def two_parts(settings: Settings) -> list[str]:
    """Two PDFs forming one invoice."""
    write_text_pdf(path=settings.data_dir / "part1.pdf", text=FIRST_PART)
    write_text_pdf(path=settings.data_dir / "part2.pdf", text=SECOND_PART)
    return ["part1.pdf", "part2.pdf"]


def test_merge_creates_one_invoice_and_hides_pages(
    settings: Settings, two_parts: list[str]
) -> None:
    merged: Document = service.create_merge(settings=settings, names=two_parts, name="FV 9")
    assert merged.page_paths == [settings.data_dir / n for n in two_parts]
    assert merged.extraction is not None
    assert merged.extraction.text.index("Faktura") < merged.extraction.text.index("Razem")
    assert merged.data is not None
    assert merged.data.invoice_number == "FV 9/2026"
    assert merged.data.gross_total == Decimal("123.00")
    documents: list[Document] = service.scan_documents(settings=settings)
    pages: list[Document] = [d for d in documents if d.merged_into]
    assert {d.name for d in pages} == set(two_parts)
    assert service.document_status(document=pages[0]) == "page of FV 9"
    summary: Summary = service.build_summary(settings=settings)
    assert summary.grand_total.count == 1
    assert summary.grand_total.gross == Decimal("123.00")


def test_extract_all_skips_pages_and_keeps_merge(settings: Settings, two_parts: list[str]) -> None:
    service.create_merge(settings=settings, names=two_parts)
    documents: list[Document] = service.extract_all(settings=settings, force=True)
    assert [d.name for d in documents if d.extraction is not None] == ["part1 [+1 pages]"]


def test_merge_validation(settings: Settings, two_parts: list[str]) -> None:
    with pytest.raises(ValueError, match="at least two"):
        service.create_merge(settings=settings, names=two_parts[:1])
    service.create_merge(settings=settings, names=two_parts)
    with pytest.raises(ValueError, match="already part of a merge"):
        service.create_merge(settings=settings, names=two_parts)


def test_unmerge_restores_pages(settings: Settings, two_parts: list[str]) -> None:
    merged: Document = service.create_merge(settings=settings, names=two_parts)
    service.remove_merge(settings=settings, name=merged.name)
    documents: list[Document] = service.scan_documents(settings=settings)
    assert sorted(d.name for d in documents) == two_parts
    assert all(d.merged_into is None for d in documents)
    with pytest.raises(KeyError):
        service.remove_merge(settings=settings, name=merged.name)


def test_merge_is_inactive_when_a_page_is_removed(settings: Settings, two_parts: list[str]) -> None:
    service.create_merge(settings=settings, names=two_parts)
    (settings.data_dir / "part2.pdf").unlink()
    assert [d.name for d in service.scan_documents(settings=settings)] == ["part1.pdf"]


def test_reocr_forces_ocr_and_stores_options(settings: Settings, two_parts: list[str]) -> None:
    options: OcrOptions = OcrOptions(psm=6, preprocess=False, force_ocr=True)
    document: Document = service.reocr_document(
        settings=settings, name="part1.pdf", options=options
    )
    assert document.extraction is not None
    assert document.extraction.method == ExtractionMethod.OCR
    assert document.extraction.ocr_options == options
    assert "Faktura" in document.extraction.text


def test_forced_extract_keeps_tuned_ocr_options(settings: Settings, two_parts: list[str]) -> None:
    options: OcrOptions = OcrOptions(psm=11, preprocess=True, force_ocr=True)
    service.reocr_document(settings=settings, name="part1.pdf", options=options)
    documents: list[Document] = service.extract_all(settings=settings, force=True)
    part1: Document = service.find_document(documents=documents, name="part1.pdf")
    assert part1.extraction is not None
    assert part1.extraction.ocr_options == options


def test_merge_images(settings: Settings) -> None:
    for name in ("photo1.jpg", "photo2.jpg"):
        write_text_image(path=settings.data_dir / name, text=f"FAKTURA {name[5]}")
    merged: Document = service.create_merge(settings=settings, names=["photo1.jpg", "photo2.jpg"])
    assert merged.extraction is not None
    assert merged.extraction.method == ExtractionMethod.OCR
    assert merged.extraction.text.upper().count("FAKTURA") == 2


def write_text_image(path: Path, text: str) -> None:
    """White image with large black text, readable by Tesseract."""
    image: np.ndarray = np.full((300, 1200, 3), 255, dtype=np.uint8)
    cv2.putText(image, text, (40, 180), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    cv2.imwrite(str(path), image)
