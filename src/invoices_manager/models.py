"""Domain models shared by the CLI, the web UI and the processing pipeline."""

from datetime import date
from decimal import Decimal
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

ZERO: Decimal = Decimal("0.00")


class ExtractionMethod(StrEnum):
    """How the raw text of a document was obtained."""

    PDF_TEXT = "pdf_text"
    OCR = "ocr"


class VatRow(BaseModel):
    """Net / VAT / gross amounts for a single VAT rate (e.g. "23", "8", "zw")."""

    rate: str
    net: Decimal
    vat: Decimal
    gross: Decimal


class InvoiceData(BaseModel):
    """Structured invoice metadata, produced by the parser, a VLM or a manual edit."""

    invoice_number: str | None = None
    issue_date: date | None = None
    seller_name: str | None = None
    seller_nip: str | None = None
    buyer_name: str | None = None
    currency: str = "PLN"
    is_correction: bool = False
    vat_rows: list[VatRow] = Field(default_factory=list)
    net_total: Decimal | None = None
    vat_total: Decimal | None = None
    gross_total: Decimal | None = None


class OcrOptions(BaseModel):
    """Tunable OCR settings, adjustable per document from the UI / CLI."""

    psm: int = Field(default=4, description="Tesseract page segmentation mode (3, 4, 6, 11)")
    preprocess: bool = Field(default=True, description="OpenCV denoise + adaptive threshold")
    force_ocr: bool = Field(default=False, description="OCR PDFs even if they have a text layer")


class Extraction(BaseModel):
    """Result of the local (text + OCR + regex) extraction of one document."""

    method: ExtractionMethod
    text: str
    data: InvoiceData
    issues: list[str] = Field(default_factory=list)
    ocr_options: OcrOptions = Field(default_factory=OcrOptions)


class MergeGroup(BaseModel):
    """Several files (pages, in order) that together form one invoice."""

    id: str
    name: str
    members: list[str] = Field(description="SHA-256 of the member files, in page order")


class Overrides(BaseModel):
    """Manual corrections stored next to the extraction; they survive re-extraction."""

    data: InvoiceData | None = None
    include: bool | None = None


class FieldDiff(BaseModel):
    """A single field where the VLM disagrees with the current effective data."""

    field: str
    current: str
    vlm: str


class VlmVerification(BaseModel):
    """Result of verifying a document with a vision language model."""

    provider: str
    model: str
    data: InvoiceData
    diffs: list[FieldDiff] = Field(default_factory=list)
    notes: str = ""


class Document(BaseModel):
    """A file in the data directory (or a merge of several) with all state attached to it.

    For a merged document ``path`` is its first page, ``pages`` lists every member file in
    order and ``sha256`` is the merge id. Member files carry ``merged_into`` instead.
    """

    path: Path
    sha256: str
    extraction: Extraction | None = None
    overrides: Overrides = Field(default_factory=Overrides)
    verification: VlmVerification | None = None
    duplicate_of: str | None = None
    merge_name: str | None = None
    pages: list[Path] = Field(default_factory=list)
    merged_into: str | None = None

    @property
    def name(self) -> str:
        """Name shown to the user: the file name, or the merge name."""
        return self.merge_name or self.path.name

    @property
    def is_merged(self) -> bool:
        """Whether this document is a merge of several files."""
        return self.merge_name is not None

    @property
    def page_paths(self) -> list[Path]:
        """Files making up the document, in page order."""
        return self.pages or [self.path]

    @property
    def data(self) -> InvoiceData | None:
        """Effective data: manual overrides win over the automatic extraction."""
        if self.overrides.data is not None:
            return self.overrides.data
        return self.extraction.data if self.extraction else None

    @property
    def issues(self) -> list[str]:
        """Problems found by validation; empty once the user saved manual overrides."""
        if self.overrides.data is not None or self.extraction is None:
            return []
        return self.extraction.issues

    @property
    def included(self) -> bool:
        """Whether the document counts towards the summary (merge members never do)."""
        if self.merged_into is not None:
            return False
        if self.overrides.include is not None:
            return self.overrides.include
        return self.duplicate_of is None


class RateTotal(BaseModel):
    """Aggregated amounts for one VAT rate."""

    rate: str
    net: Decimal = ZERO
    vat: Decimal = ZERO
    gross: Decimal = ZERO


class CostBucket(BaseModel):
    """Aggregated amounts for a group of invoices (everything, or one buyer)."""

    label: str
    count: int = 0
    net: Decimal = ZERO
    vat: Decimal = ZERO
    gross: Decimal = ZERO
    by_rate: list[RateTotal] = Field(default_factory=list)


class Summary(BaseModel):
    """Cost summary across all included invoices."""

    grand_total: CostBucket
    per_buyer: list[CostBucket]
    excluded: list[str] = Field(default_factory=list)
    needs_review: list[str] = Field(default_factory=list)
    skipped_currency: list[str] = Field(default_factory=list)
