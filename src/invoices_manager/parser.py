"""Heuristic (regex) parser for Polish invoices; works on PDF text layers and OCR output."""

import re
from datetime import date
from decimal import Decimal

from invoices_manager.amounts import (
    AmountTriple,
    best_triples_per_rate,
    find_amounts,
    find_triples,
)
from invoices_manager.models import InvoiceData, VatRow

NBSP: str = "\u00a0"
POLISH_MONTHS: dict[str, int] = {
    "sty": 1, "lut": 2, "mar": 3, "kwi": 4, "maj": 5, "cze": 6,
    "lip": 7, "sie": 8, "wrz": 9, "paź": 10, "paz": 10, "lis": 11, "gru": 12,
}  # fmt: skip
NIP_WEIGHTS: tuple[int, ...] = (6, 5, 7, 2, 3, 4, 5, 6, 7)
LABEL_LOOKAHEAD_LINES: int = 3
MAX_PARTY_NAME_LEN: int = 80
GROSS_LABEL_REACH_CHARS: int = 60
EXEMPT_RATE: str = "zw"

DATE_RE: re.Pattern[str] = re.compile(
    r"\b(?:(\d{4})[-./](\d{1,2})[-./](\d{1,2})"
    r"|(\d{1,2})[-./](\d{1,2})[-./](\d{4})"
    r"|(\d{1,2})\s+([a-ząćęłńóśźż]{3,})\s+(\d{4}))\b",
    re.IGNORECASE,
)
MIN_INVOICE_NUMBER_LEN: int = 5
INVOICE_HEADER_LINE_RE: re.Pattern[str] = re.compile(
    r"^(?:korekta faktury|faktura|invoice)(?:\s+vat)?(?:\s+sprzedaży)?"
    r"(?:\s+(?:nr|numer|no\.?|number))?\s*:?\s*(.*)$",
    re.IGNORECASE,
)
INVOICE_NUMBER_TOKEN_RE: re.Pattern[str] = re.compile(
    r"^(?:(?:nr|numer|no\.?)\s*:?\s*)?"
    r"((?-i:[A-Z]{1,5} )?[A-Z0-9(][A-Z0-9()/\-_.]*\d[A-Z0-9()/\-_.]*)",
    re.IGNORECASE,
)
INVOICE_NUMBER_LABEL_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:nr faktury|numer faktury|invoice number|numer dokumentu|nr dokumentu|nr\s*:)\s*:?",
    re.IGNORECASE,
)
ISSUE_DATE_LABEL_RE: re.Pattern[str] = re.compile(
    r"data wystawienia|date of invoice|data faktury|invoice date", re.IGNORECASE
)
SELLER_LABEL_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:sprzedawca|sprzedający|wystawca|seller)\b\s*:?", re.IGNORECASE
)
BUYER_LABEL_RE: re.Pattern[str] = re.compile(
    r"^\s*(?:sprzedawca\s+)?(?:nabywca|kupujący|odbiorca|płatnik|buyer|bill to|to)\b\s*:?",
    re.IGNORECASE,
)
PARTY_NOISE_RE: re.Pattern[str] = re.compile(
    r"^(?:nabywca|sprzedawca|kupujący|odbiorca|data|nip|faktura|miejsce|lp\b|polska$"
    r"|płatność|adres|nr\b|numer|tel|strona)",
    re.IGNORECASE,
)
NIP_RE: re.Pattern[str] = re.compile(
    r"(?:NIP|VAT Registration Number|VAT UE)\s*:?\s*(?:PL)?\s*(\d[\d\- ]{8,14}\d)",
    re.IGNORECASE,
)
STRONG_GROSS_LABEL_RE: re.Pattern[str] = re.compile(
    r"do zapłaty|zapłacono|kwota opłacona|do zwrotu", re.IGNORECASE
)
WEAK_GROSS_LABEL_RE: re.Pattern[str] = re.compile(r"\b(?:total|razem|suma)\b", re.IGNORECASE)
EXEMPT_RE: re.Pattern[str] = re.compile(r"zwolni|\bzw\b|\bnp\b|\b0 ?%", re.IGNORECASE)
CORRECTION_RE: re.Pattern[str] = re.compile(r"\bkorekt|korygując", re.IGNORECASE)
FOREIGN_CURRENCY_RE: re.Pattern[str] = re.compile(r"\b(EUR|USD|GBP|CHF)\b")
PLN_RE: re.Pattern[str] = re.compile(r"\bPLN\b|zł", re.IGNORECASE)
LABEL_LIKE_RE: re.Pattern[str] = re.compile(r":\s*$")
SPACED_LETTERS_RE: re.Pattern[str] = re.compile(r"\b(?:\w ){3,}\w\b")
NIP_SUFFIX_RE: re.Pattern[str] = re.compile(r"\s*,?\s*(?:NIP|ul\.|tel).*$", re.IGNORECASE)


def parse_invoice(text: str) -> InvoiceData:
    """Extract structured invoice data from raw text."""
    normalized: str = text.replace(NBSP, " ")
    lines: list[str] = [line.strip() for line in normalized.splitlines() if line.strip()]
    rows: list[VatRow] = find_vat_rows(text=normalized)
    gross: Decimal | None = (
        sum_or_none(values=[r.gross for r in rows]) if rows else find_any_gross(text=normalized)
    )
    return InvoiceData(
        invoice_number=find_invoice_number(text=normalized, lines=lines),
        issue_date=find_issue_date(text=normalized, lines=lines),
        seller_name=find_seller_name(lines=lines),
        seller_nip=find_seller_nip(text=normalized),
        buyer_name=find_buyer_name(lines=lines),
        currency=find_currency(text=normalized),
        is_correction=CORRECTION_RE.search(normalized) is not None,
        vat_rows=rows,
        net_total=sum_or_none(values=[r.net for r in rows]),
        vat_total=sum_or_none(values=[r.vat for r in rows]),
        gross_total=gross,
    )


def validate_invoice(data: InvoiceData, text: str) -> list[str]:
    """Return human readable problems that make the parsed data unreliable."""
    issues: list[str] = []
    if not data.invoice_number:
        issues.append("invoice number not found")
    if data.issue_date is None:
        issues.append("issue date not found")
    if not data.buyer_name:
        issues.append("buyer not found")
    if not data.vat_rows:
        issues.append("VAT breakdown not found")
    if data.gross_total is None:
        issues.append("gross total not found")
    if data.is_correction:
        issues.append("correction invoice: amounts must be the difference, verify manually")
    labelled: Decimal | None = find_strong_gross(text=text.replace(NBSP, " "))
    if data.vat_rows and labelled is not None and labelled != data.gross_total:
        issues.append(f"gross mismatch: VAT rows {data.gross_total} vs 'do zapłaty' {labelled}")
    return issues


def find_vat_rows(text: str) -> list[VatRow]:
    """Per-rate VAT rows from consistent amount triples, or a single VAT-exempt row."""
    triples: list[AmountTriple] = best_triples_per_rate(
        triples=find_triples(amounts=find_amounts(text=text))
    )
    if triples:
        return [VatRow(rate=t.rate, net=t.net, vat=t.vat, gross=t.gross) for t in triples]
    gross: Decimal | None = find_any_gross(text=text)
    if gross is not None and EXEMPT_RE.search(text):
        return [VatRow(rate=EXEMPT_RATE, net=gross, vat=Decimal("0.00"), gross=gross)]
    return []


def find_any_gross(text: str) -> Decimal | None:
    """Gross from a 'do zapłaty' style label, falling back to 'razem' / 'total' labels."""
    strong: Decimal | None = find_strong_gross(text=text)
    if strong is not None:
        return strong
    candidates: list[Decimal] = [
        max(amounts) for amounts in amounts_after_label(text=text, label=WEAK_GROSS_LABEL_RE)
    ]
    return max(candidates) if candidates else None


def find_strong_gross(text: str) -> Decimal | None:
    """First non-zero amount after a 'do zapłaty' / 'zapłacono' label."""
    for amounts in amounts_after_label(text=text, label=STRONG_GROSS_LABEL_RE):
        return amounts[0]
    return None


def amounts_after_label(text: str, label: re.Pattern[str]) -> list[list[Decimal]]:
    """For every label occurrence, the non-zero amounts that closely follow it."""
    found: list[list[Decimal]] = []
    for match in label.finditer(text):
        window: str = text[match.end() : match.end() + GROSS_LABEL_REACH_CHARS]
        amounts: list[Decimal] = [a for a in find_amounts(text=window) if a != 0]
        if amounts:
            found.append(amounts)
    return found


def find_invoice_number(text: str, lines: list[str]) -> str | None:
    """Invoice number from a 'Faktura VAT [nr] X' header (same or next line) or a label."""
    for index, line in enumerate(lines):
        header: re.Match[str] | None = INVOICE_HEADER_LINE_RE.match(line)
        if header is None:
            continue
        rest: str = header.group(1).strip()
        candidates: list[str] = [rest] if rest else lines[index + 1 : index + LABEL_LOOKAHEAD_LINES]
        for candidate in candidates:
            number: str | None = invoice_number_token(text=candidate, allow_date=True)
            if number:
                return number
    for index, line in enumerate(lines):
        if not INVOICE_NUMBER_LABEL_RE.match(line):
            continue
        for candidate in label_candidates(lines=lines, index=index, label=INVOICE_NUMBER_LABEL_RE):
            for token in candidate.split():
                number = invoice_number_token(text=token, allow_date=False)
                if number:
                    return number
    return None


def invoice_number_token(text: str, allow_date: bool) -> str | None:
    """An invoice-number-looking token at the start of text; short tokens are rejected.

    Numbers like '12/12/2026' are legitimate after a 'Faktura' header, but next to a bare
    label they are far more likely to be the issue date, hence ``allow_date``.
    """
    match: re.Match[str] | None = INVOICE_NUMBER_TOKEN_RE.match(text.strip())
    if match is None:
        return None
    token: str = match.group(1).strip(".-_/,")
    if len(token) < MIN_INVOICE_NUMBER_LEN:
        return None
    if not allow_date and DATE_RE.fullmatch(token):
        return None
    return token


def find_issue_date(text: str, lines: list[str]) -> date | None:
    """Issue date near a 'Data wystawienia' label, falling back to the first date in the text."""
    for index, line in enumerate(lines):
        if not ISSUE_DATE_LABEL_RE.search(line):
            continue
        candidates: list[str] = [line, *lines[index + 1 : index + LABEL_LOOKAHEAD_LINES]]
        if index > 0:
            candidates.append(lines[index - 1])
        for candidate in candidates:
            found: date | None = first_date(text=candidate)
            if found:
                return found
    return first_date(text=text)


def first_date(text: str) -> date | None:
    """Return the first valid date found in text."""
    for match in DATE_RE.finditer(text):
        parsed: date | None = date_from_match(match=match)
        if parsed:
            return parsed
    return None


def date_from_match(match: re.Match[str]) -> date | None:
    """Convert a DATE_RE match into a date, or None when it is not a real calendar date."""
    groups: tuple[str | None, ...] = match.groups()
    try:
        if groups[0]:
            return date(int(groups[0]), int(groups[1] or 0), int(groups[2] or 0))
        if groups[3]:
            return date(int(groups[5] or 0), int(groups[4] or 0), int(groups[3]))
        month: int | None = POLISH_MONTHS.get((groups[7] or "")[:3].casefold())
        if month is None:
            return None
        return date(int(groups[8] or 0), month, int(groups[6] or 0))
    except ValueError:
        return None


def find_seller_name(lines: list[str]) -> str | None:
    """Seller name after the 'Sprzedawca' label, otherwise the first line of the document."""
    found: str | None = find_party(lines=lines, label=SELLER_LABEL_RE)
    if found:
        return found
    return clean_party_name(raw=lines[0]) if lines else None


def find_buyer_name(lines: list[str]) -> str | None:
    """Buyer name after a 'Nabywca' / 'Kupujący' / 'To:' label."""
    return find_party(lines=lines, label=BUYER_LABEL_RE)


def find_party(lines: list[str], label: re.Pattern[str]) -> str | None:
    """First plausible party name next to a label."""
    for index, line in enumerate(lines):
        if not label.match(line):
            continue
        for candidate in label_candidates(lines=lines, index=index, label=label):
            name: str | None = clean_party_name(raw=candidate)
            if name and not PARTY_NOISE_RE.match(name):
                return name
    return None


def label_candidates(lines: list[str], index: int, label: re.Pattern[str]) -> list[str]:
    """Possible values for a label: same line, the following lines, then the previous line."""
    remainder: str = label.sub("", lines[index], count=1).strip(" :")
    following: list[str] = lines[index + 1 : index + LABEL_LOOKAHEAD_LINES]
    previous: list[str] = [lines[index - 1]] if index > 0 else []
    candidates: list[str] = [remainder, *following, *previous]
    return [c for c in candidates if c and not LABEL_LIKE_RE.search(c)]


def find_seller_nip(text: str) -> str | None:
    """First checksum-valid NIP in the document (the seller's is printed first in practice)."""
    for match in NIP_RE.finditer(text):
        digits: str = re.sub(r"\D", "", match.group(1))
        if is_valid_nip(nip=digits):
            return digits
    return None


def is_valid_nip(nip: str) -> bool:
    """Validate a Polish NIP using its checksum digit."""
    if len(nip) != 10 or not nip.isdigit():
        return False
    checksum: int = sum(int(d) * w for d, w in zip(nip, NIP_WEIGHTS, strict=False)) % 11
    return checksum == int(nip[9])


def find_currency(text: str) -> str:
    """PLN unless the document only mentions a foreign currency."""
    foreign: re.Match[str] | None = FOREIGN_CURRENCY_RE.search(text)
    if foreign and not PLN_RE.search(text):
        return foreign.group(1)
    return "PLN"


def clean_party_name(raw: str) -> str | None:
    """Normalise whitespace, collapse 'L E R O Y' spacing and drop trailing NIP/address parts."""
    collapsed: str = SPACED_LETTERS_RE.sub(
        lambda m: m.group(0).replace(" ", ""), " ".join(raw.split())
    )
    stripped: str = NIP_SUFFIX_RE.sub("", collapsed).strip(" ,:;")
    if not stripped or not any(ch.isalpha() for ch in stripped):
        return None
    return stripped[:MAX_PARTY_NAME_LEN]


def sum_or_none(values: list[Decimal]) -> Decimal | None:
    """Sum of values, or None for an empty list."""
    return sum(values, Decimal("0.00")) if values else None
