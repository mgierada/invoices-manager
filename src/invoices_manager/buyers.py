"""Buyer name normalisation and cross-document resolution against known buyers.

Two-column layouts ("Sprzedawca  Nabywca" side by side) and OCR noise make the label-based
buyer unreliable. Buyers that appear cleanly on several invoices are learned and then searched
for in every document's text.
"""

import re
from collections import Counter

from invoices_manager.models import InvoiceData

MIN_OCCURRENCES_TO_LEARN: int = 2
MIN_LETTER_RATIO: float = 0.8
MAX_NAME_WORDS: int = 4
BUYER_LABEL_RE: re.Pattern[str] = re.compile(r"nabywca|kupujący|buyer|\bto:", re.IGNORECASE)


def buyer_key(name: str) -> frozenset[str]:
    """Order and case insensitive identity of a name ('GIERADA KAMILA' == 'Kamila Gierada')."""
    return frozenset(re.findall(r"[^\W\d_]+", name.casefold()))


def display_name(name: str) -> str:
    """Title-case names written in all caps, keep everything else as written."""
    compact: str = " ".join(name.split())
    return compact.title() if compact.isupper() else compact


def is_person_like(name: str) -> bool:
    """Short, letters-only names are good candidates for learning."""
    words: list[str] = name.split()
    return 2 <= len(words) <= MAX_NAME_WORDS and all(w.isalpha() for w in words)


def learn_known_buyers(parsed: list[InvoiceData], extra: list[str]) -> list[str]:
    """Buyer names seen on several invoices (where buyer != seller), plus configured extras."""
    counts: Counter[frozenset[str]] = Counter()
    names: dict[frozenset[str], str] = {}
    for data in parsed:
        buyer: str | None = data.buyer_name
        if not buyer or not is_person_like(name=buyer) or buyer == data.seller_name:
            continue
        key: frozenset[str] = buyer_key(name=buyer)
        counts[key] += 1
        names.setdefault(key, display_name(name=buyer))
    learned: list[str] = [names[k] for k, n in counts.items() if n >= MIN_OCCURRENCES_TO_LEARN]
    extra_names: list[str] = [display_name(name=e) for e in extra if e.strip()]
    unique: dict[frozenset[str], str] = {buyer_key(name=n): n for n in [*learned, *extra_names]}
    return list(unique.values())


def resolve_buyer(data: InvoiceData, text: str, known: list[str]) -> str | None:
    """Best buyer name for one invoice given the learned known buyers."""
    parsed: str | None = data.buyer_name
    if parsed:
        parsed_key: frozenset[str] = buyer_key(name=parsed)
        for name in known:
            if buyer_key(name=name) <= parsed_key:
                return name
    found: str | None = find_known_in_text(text=text, known=known)
    if found:
        return found
    if parsed and parsed != data.seller_name and is_name_like(name=parsed):
        return display_name(name=parsed)
    return None


def is_name_like(name: str) -> bool:
    """Reject OCR noise such as 'K28921': names are (almost) all letters."""
    chars: str = name.replace(" ", "")
    letters: int = sum(ch.isalpha() for ch in chars)
    return bool(chars) and letters / len(chars) >= MIN_LETTER_RATIO


def find_known_in_text(text: str, known: list[str]) -> str | None:
    """Known buyer mentioned in the text, preferring the one right after a 'Nabywca' label."""
    label: re.Match[str] | None = BUYER_LABEL_RE.search(text)
    label_pos: int = label.start() if label else 0
    best: tuple[int, str] | None = None
    for name in known:
        for match in name_pattern(name=name).finditer(text):
            distance: int = match.start() - label_pos
            score: int = distance if distance >= 0 else len(text) + abs(distance)
            if best is None or score < best[0]:
                best = (score, name)
    return best[1] if best else None


def name_pattern(name: str) -> re.Pattern[str]:
    """Regex matching the name's words in either order, across whitespace and newlines."""
    words: list[str] = [re.escape(w) for w in name.split()]
    forward: str = r"\s+".join(words)
    backward: str = r"\s+".join(reversed(words))
    return re.compile(rf"\b(?:{forward}|{backward})\b", re.IGNORECASE)
