"""Cost summary: grand total and per-buyer totals with a net / VAT / gross breakdown per rate."""

import csv
import io
from decimal import Decimal

from invoices_manager.buyers import buyer_key, display_name
from invoices_manager.models import CostBucket, Document, InvoiceData, RateTotal, Summary

BASE_CURRENCY: str = "PLN"
UNASSIGNED_BUYER: str = "(unassigned)"
UNKNOWN_RATE: str = "unknown"


def summarize(documents: list[Document]) -> Summary:
    """Aggregate all included, base-currency invoices."""
    grand: CostBucket = CostBucket(label="Grand total")
    buyers: dict[frozenset[str], CostBucket] = {}
    excluded: list[str] = []
    needs_review: list[str] = []
    skipped_currency: list[str] = []
    for doc in documents:
        data: InvoiceData | None = doc.data
        if not doc.included or data is None:
            excluded.append(doc.name)
            continue
        if data.currency != BASE_CURRENCY:
            skipped_currency.append(f"{doc.name} ({data.currency})")
            continue
        if doc.issues:
            needs_review.append(doc.name)
        label: str = display_name(name=data.buyer_name) if data.buyer_name else UNASSIGNED_BUYER
        bucket: CostBucket = buyers.setdefault(buyer_key(name=label), CostBucket(label=label))
        add_invoice(bucket=grand, data=data)
        add_invoice(bucket=bucket, data=data)
    return Summary(
        grand_total=grand,
        per_buyer=sorted(buyers.values(), key=lambda b: -b.gross),
        excluded=excluded,
        needs_review=needs_review,
        skipped_currency=skipped_currency,
    )


def add_invoice(bucket: CostBucket, data: InvoiceData) -> None:
    """Add one invoice's amounts to a bucket (mutates the bucket)."""
    bucket.count += 1
    if not data.vat_rows:
        gross: Decimal = data.gross_total or Decimal(0)
        add_to_rate(bucket=bucket, rate=UNKNOWN_RATE, net=Decimal(0), vat=Decimal(0), gross=gross)
        return
    for row in data.vat_rows:
        add_to_rate(bucket=bucket, rate=row.rate, net=row.net, vat=row.vat, gross=row.gross)


def add_to_rate(bucket: CostBucket, rate: str, net: Decimal, vat: Decimal, gross: Decimal) -> None:
    """Add amounts to the bucket totals and to its per-rate line."""
    bucket.net += net
    bucket.vat += vat
    bucket.gross += gross
    line: RateTotal | None = next((r for r in bucket.by_rate if r.rate == rate), None)
    if line is None:
        line = RateTotal(rate=rate)
        bucket.by_rate.append(line)
        bucket.by_rate.sort(key=rate_sort_key)
    line.net += net
    line.vat += vat
    line.gross += gross


def rate_sort_key(line: RateTotal) -> tuple[int, str]:
    """Numeric rates first (highest first), then 'zw' / 'unknown'."""
    return (-int(line.rate), "") if line.rate.isdigit() else (1, line.rate)


def rate_label(rate: str) -> str:
    """'23' -> '23%'; 'zw' and 'unknown' unchanged."""
    return f"{rate}%" if rate.isdigit() else rate


def summary_to_csv(result: Summary) -> str:
    """Flat CSV: one line per (group, VAT rate) plus a total line per group."""
    buffer: io.StringIO = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["group", "invoices", "vat_rate", "net", "vat", "gross"])
    for bucket in [result.grand_total, *result.per_buyer]:
        for line in bucket.by_rate:
            writer.writerow([bucket.label, bucket.count, line.rate, line.net, line.vat, line.gross])
        writer.writerow([bucket.label, bucket.count, "total", bucket.net, bucket.vat, bucket.gross])
    return buffer.getvalue()
