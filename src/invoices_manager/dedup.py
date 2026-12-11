"""Duplicate detection: identical files (same SHA-256) and the same invoice saved twice."""

import re

from invoices_manager.models import Document, InvoiceData


def mark_duplicates(documents: list[Document]) -> list[Document]:
    """Return documents with ``duplicate_of`` set; the first file (by name) stays canonical."""
    ordered: list[Document] = sorted(documents, key=lambda d: d.name.casefold())
    first_by_hash: dict[str, str] = {}
    first_by_invoice: dict[str, str] = {}
    result: list[Document] = []
    for doc in ordered:
        if doc.merged_into is not None:
            result.append(doc)  # pages of a merge are represented by the merged document
            continue
        original: str | None = first_by_hash.get(doc.sha256)
        key: str | None = invoice_key(data=doc.data)
        if original is None and key is not None:
            original = first_by_invoice.get(key)
        first_by_hash.setdefault(doc.sha256, doc.name)
        if key is not None:
            first_by_invoice.setdefault(key, doc.name)
        result.append(doc.model_copy(update={"duplicate_of": original}))
    return result


def invoice_key(data: InvoiceData | None) -> str | None:
    """Identity of an invoice: seller (NIP, else name) + normalised invoice number."""
    if data is None or not data.invoice_number:
        return None
    seller: str | None = data.seller_nip or (data.seller_name or "").casefold() or None
    if seller is None:
        return None
    number: str = re.sub(r"[\s\-_]", "", data.invoice_number.upper())
    return f"{seller}|{number}"
