"""Provider-agnostic VLM request pieces: prompt, output schema, input encoding, result mapping."""

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from pydantic import BaseModel, Field

from invoices_manager.models import FieldDiff, InvoiceData, VatRow
from invoices_manager.text_extraction import load_image

MAX_IMAGE_BYTES: int = 3_500_000
MAX_IMAGE_SIDE_PX: int = 2400
JPEG_QUALITY: int = 85
CENT: Decimal = Decimal("0.01")
COMPARED_FIELDS: tuple[str, ...] = (
    "invoice_number",
    "issue_date",
    "seller_name",
    "seller_nip",
    "buyer_name",
    "currency",
    "is_correction",
    "net_total",
    "vat_total",
    "gross_total",
)

SYSTEM_PROMPT: str = """\
You read scanned and digital invoices, mostly Polish (faktura VAT, faktura korygująca, \
paragon z NIP), and return their key data as structured output.

Field guidance:
- invoice_number: the document number exactly as printed (e.g. "FS 3563/2026"), not an order \
or KSeF number.
- issue_date: "Data wystawienia" as YYYY-MM-DD.
- seller_name / buyer_name: "Sprzedawca" and "Nabywca" names only (no address, no NIP). \
For people, write "First Last".
- seller_nip: the seller's 10-digit NIP, digits only.
- currency: ISO code, normally PLN.
- vat_rows: one row per VAT rate from the VAT summary ("Tabela VAT", "W tym", "Razem"), \
rate as "23", "8", "5", "0", "zw" or "np". Amounts in the invoice currency.
- Correction invoices (korekta): set is_correction and return the difference \
("różnica" / "do zwrotu"), negative when the amount decreases, not the totals after correction.
- gross_total: total gross amount ("Razem do zapłaty", "Wartość brutto").
- notes: short remarks about anything unreadable, ambiguous or unusual. Empty if none.
Use null for anything that is not on the document. Never guess numbers."""

USER_PROMPT: str = "Extract the invoice data from this document."
MULTI_PAGE_PROMPT: str = (
    "These {count} files are consecutive parts of ONE invoice, in order. "
    "Extract the data of that single invoice."
)


class VlmVatRow(BaseModel):
    """VAT summary row as returned by the model."""

    rate: str = Field(description='VAT rate: "23", "8", "5", "0", "zw" or "np"')
    net: float
    vat: float
    gross: float


class VlmInvoice(BaseModel):
    """Structured output schema requested from the VLM."""

    invoice_number: str | None
    issue_date: str | None = Field(description="YYYY-MM-DD")
    seller_name: str | None
    seller_nip: str | None = Field(description="10 digits, no separators")
    buyer_name: str | None
    currency: str
    is_correction: bool
    vat_rows: list[VlmVatRow]
    gross_total: float | None
    notes: str


@dataclass(frozen=True)
class DocumentInput:
    """A document ready to send to a VLM."""

    kind: str  # "pdf" or "image"
    format: str  # "pdf", "jpeg" or "png"
    data: bytes


def user_prompt(page_count: int) -> str:
    """Instruction text; multi-file invoices are announced as one invoice."""
    return USER_PROMPT if page_count == 1 else MULTI_PAGE_PROMPT.format(count=page_count)


def load_document_input(path: Path) -> DocumentInput:
    """Read a PDF as-is; downscale/re-encode big images to stay under provider limits."""
    suffix: str = path.suffix.lower()
    if suffix == ".pdf":
        return DocumentInput(kind="pdf", format="pdf", data=path.read_bytes())
    raw: bytes = path.read_bytes()
    image_format: str = "png" if suffix == ".png" else "jpeg"
    if len(raw) <= MAX_IMAGE_BYTES:
        return DocumentInput(kind="image", format=image_format, data=raw)
    return DocumentInput(kind="image", format="jpeg", data=shrink_image(path=path))


def shrink_image(path: Path) -> bytes:
    """Downscale the longest side to MAX_IMAGE_SIDE_PX and encode as JPEG."""
    image: np.ndarray = load_image(path=path)
    scale: float = min(1.0, MAX_IMAGE_SIDE_PX / max(image.shape[:2]))
    resized: np.ndarray = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if not ok:
        raise ValueError(f"Cannot encode image: {path}")
    return encoded.tobytes()


def strict_json_schema() -> dict[str, Any]:
    """VlmInvoice JSON schema with every property required and no extra properties."""
    schema: dict[str, Any] = VlmInvoice.model_json_schema()
    for node in [schema, *schema.get("$defs", {}).values()]:
        if node.get("type") == "object":
            node["additionalProperties"] = False
            node["required"] = list(node.get("properties", {}))
    return schema


def parse_vlm_json(text: str) -> VlmInvoice:
    """Validate the model's JSON text output."""
    return VlmInvoice.model_validate(json.loads(text))


def to_invoice_data(result: VlmInvoice) -> InvoiceData:
    """Map the VLM output onto the domain model (floats -> Decimals, dates parsed)."""
    rows: list[VatRow] = [
        VatRow(
            rate=r.rate,
            net=to_money(value=r.net),
            vat=to_money(value=r.vat),
            gross=to_money(value=r.gross),
        )
        for r in result.vat_rows
    ]
    return InvoiceData(
        invoice_number=result.invoice_number,
        issue_date=parse_iso_date(value=result.issue_date),
        seller_name=result.seller_name,
        seller_nip=result.seller_nip,
        buyer_name=result.buyer_name,
        currency=result.currency or "PLN",
        is_correction=result.is_correction,
        vat_rows=rows,
        net_total=sum((r.net for r in rows), Decimal("0.00")) if rows else None,
        vat_total=sum((r.vat for r in rows), Decimal("0.00")) if rows else None,
        gross_total=to_money(value=result.gross_total) if result.gross_total is not None else None,
    )


def to_money(value: float) -> Decimal:
    """Round a float amount to cents."""
    return Decimal(str(value)).quantize(CENT)


def parse_iso_date(value: str | None) -> date | None:
    """Parse YYYY-MM-DD, returning None for missing or malformed values."""
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def diff_invoices(current: InvoiceData | None, vlm: InvoiceData) -> list[FieldDiff]:
    """Fields where the VLM result differs from the current effective data."""
    base: InvoiceData = current or InvoiceData()
    diffs: list[FieldDiff] = [
        FieldDiff(field=name, current=str(getattr(base, name)), vlm=str(getattr(vlm, name)))
        for name in COMPARED_FIELDS
        if normalize(value=getattr(base, name)) != normalize(value=getattr(vlm, name))
    ]
    if rows_signature(data=base) != rows_signature(data=vlm):
        diffs.append(
            FieldDiff(
                field="vat_rows",
                current=rows_signature(data=base),
                vlm=rows_signature(data=vlm),
            )
        )
    return diffs


def normalize(value: object) -> str:
    """Comparison form: case and whitespace insensitive."""
    return " ".join(str(value).casefold().split()) if value is not None else ""


def rows_signature(data: InvoiceData) -> str:
    """Compact, order independent representation of the VAT rows."""
    rows: list[str] = sorted(f"{r.rate}: {r.net} / {r.vat} / {r.gross}" for r in data.vat_rows)
    return "; ".join(rows)
