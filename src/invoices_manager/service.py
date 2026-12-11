"""Application service: every operation offered by both the CLI and the web UI lives here."""

import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from invoices_manager import store
from invoices_manager.buyers import buyer_key, learn_known_buyers, resolve_buyer
from invoices_manager.config import SUPPORTED_SUFFIXES, Settings
from invoices_manager.dedup import mark_duplicates
from invoices_manager.models import (
    Document,
    Extraction,
    InvoiceData,
    MergeGroup,
    OcrOptions,
    Overrides,
    Summary,
    VlmVerification,
)
from invoices_manager.parser import parse_invoice, validate_invoice
from invoices_manager.summary import summarize
from invoices_manager.text_extraction import RawText, extract_text
from invoices_manager.vlm import VlmProvider, build_provider, verify_document

ProgressCallback = Callable[[int, int, str], None]
VLM_WORKERS: int = 4
KNOWN_BUYERS_ENV: str = "KNOWN_BUYERS"


@dataclass(frozen=True)
class VerifyFailure:
    """A document the VLM could not verify."""

    name: str
    error: str


@dataclass(frozen=True)
class DocumentText:
    """Text of one document plus the OCR options used to obtain it."""

    raw: RawText
    options: OcrOptions


def noop_progress(done: int, total: int, name: str) -> None:
    """Default progress callback that does nothing."""


def scan_documents(settings: Settings) -> list[Document]:
    """Files in the data dir plus merged documents, with cached state and duplicates marked."""
    paths: list[Path] = sorted(
        p
        for p in settings.data_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
    )
    files: list[Document] = [load_document(settings=settings, path=p) for p in paths]
    by_sha: dict[str, Document] = {}
    for doc in files:
        by_sha.setdefault(doc.sha256, doc)
    merged: list[Document] = []
    member_of: dict[str, str] = {}
    for group in store.load_merges(cache_dir=settings.cache_dir):
        members: list[Document] = [by_sha[sha] for sha in group.members if sha in by_sha]
        if len(members) != len(group.members):
            continue  # a member file was removed from the data dir; the merge is inactive
        merged.append(load_merged(settings=settings, group=group, members=members))
        member_of.update({sha: group.name for sha in group.members})
    marked: list[Document] = [
        d.model_copy(update={"merged_into": member_of.get(d.sha256)}) for d in files
    ]
    return mark_duplicates(documents=[*marked, *merged])


def load_document(settings: Settings, path: Path) -> Document:
    """Build a Document from a file and everything cached for its hash."""
    return load_cached(settings=settings, sha256=store.file_sha256(path=path), path=path)


def load_merged(settings: Settings, group: MergeGroup, members: list[Document]) -> Document:
    """Build the Document of a merge; its cache lives under the merge id."""
    document: Document = load_cached(settings=settings, sha256=group.id, path=members[0].path)
    return document.model_copy(
        update={"merge_name": group.name, "pages": [m.path for m in members]}
    )


def load_cached(settings: Settings, sha256: str, path: Path) -> Document:
    """Document with extraction, overrides and verification loaded from the cache."""
    return Document(
        path=path,
        sha256=sha256,
        extraction=store.load_extraction(cache_dir=settings.cache_dir, sha256=sha256),
        overrides=store.load_overrides(cache_dir=settings.cache_dir, sha256=sha256),
        verification=store.load_verification(cache_dir=settings.cache_dir, sha256=sha256),
    )


def extract_all(
    settings: Settings, force: bool = False, progress: ProgressCallback = noop_progress
) -> list[Document]:
    """Run text extraction / OCR + parsing for new documents (all of them with ``force``).

    Merge members are skipped (their merge is extracted instead). A forced re-run keeps
    each document's last OCR options, so manual tuning is not lost.
    """
    documents: list[Document] = [
        d for d in scan_documents(settings=settings) if d.merged_into is None
    ]
    texts: dict[str, DocumentText] = {}
    for index, doc in enumerate(documents, start=1):
        progress(index, len(documents), doc.name)
        if doc.sha256 in texts:
            continue
        texts[doc.sha256] = document_text(settings=settings, document=doc, force=force)
    parsed: dict[str, InvoiceData] = {
        sha: parse_invoice(text=text.raw.text) for sha, text in texts.items()
    }
    known: list[str] = known_buyers(parsed=list(parsed.values()))
    for sha, text in texts.items():
        extraction: Extraction = build_extraction(text=text, data=parsed[sha], known=known)
        store.save_extraction(cache_dir=settings.cache_dir, sha256=sha, extraction=extraction)
    return scan_documents(settings=settings)


def document_text(settings: Settings, document: Document, force: bool) -> DocumentText:
    """Cached text, or a fresh extraction with the document's last OCR options."""
    cached: Extraction | None = document.extraction
    options: OcrOptions = cached.ocr_options if cached else OcrOptions()
    if cached is not None and not force:
        return DocumentText(raw=RawText(text=cached.text, method=cached.method), options=options)
    raw: RawText = extract_text(
        paths=document.page_paths, ocr_languages=settings.ocr_languages, options=options
    )
    return DocumentText(raw=raw, options=options)


def reocr_document(settings: Settings, name: str, options: OcrOptions) -> Document:
    """Re-run text extraction / OCR for one document with explicit OCR options."""
    documents: list[Document] = scan_documents(settings=settings)
    document: Document = find_document(documents=documents, name=name)
    raw: RawText = extract_text(
        paths=document.page_paths, ocr_languages=settings.ocr_languages, options=options
    )
    data: InvoiceData = parse_invoice(text=raw.text)
    others: list[InvoiceData] = [
        d.extraction.data
        for d in documents
        if d.extraction is not None and d.sha256 != document.sha256 and d.merged_into is None
    ]
    extraction: Extraction = build_extraction(
        text=DocumentText(raw=raw, options=options),
        data=data,
        known=known_buyers(parsed=[*others, data]),
    )
    store.save_extraction(
        cache_dir=settings.cache_dir, sha256=document.sha256, extraction=extraction
    )
    return find_document(documents=scan_documents(settings=settings), name=name)


def known_buyers(parsed: list[InvoiceData]) -> list[str]:
    """Buyers learned across invoices plus the ones configured in KNOWN_BUYERS."""
    extra: list[str] = os.environ.get(KNOWN_BUYERS_ENV, "").split(",")
    return learn_known_buyers(parsed=parsed, extra=extra)


def build_extraction(text: DocumentText, data: InvoiceData, known: list[str]) -> Extraction:
    """Resolve the buyer against known buyers, validate and package the extraction."""
    buyer: str | None = resolve_buyer(data=data, text=text.raw.text, known=known)
    seller: str | None = data.seller_name
    if buyer and seller and buyer_key(name=buyer) == buyer_key(name=seller):
        seller = None  # two-column layout: the label picked the buyer as seller
    resolved: InvoiceData = data.model_copy(update={"buyer_name": buyer, "seller_name": seller})
    return Extraction(
        method=text.raw.method,
        text=text.raw.text,
        data=resolved,
        issues=validate_invoice(data=resolved, text=text.raw.text),
        ocr_options=text.options,
    )


def create_merge(settings: Settings, names: list[str], name: str | None = None) -> Document:
    """Merge files (in the given page order) into one invoice and extract it."""
    documents: list[Document] = scan_documents(settings=settings)
    selected: list[Document] = [find_document(documents=documents, name=n) for n in names]
    validate_merge_selection(selected=selected)
    merge_name: str = (name or "").strip() or default_merge_name(selected=selected)
    if any(d.name == merge_name for d in documents):
        raise ValueError(f"Name {merge_name!r} is already used")
    members: list[str] = [d.sha256 for d in selected]
    group: MergeGroup = MergeGroup(
        id=store.merge_id(members=members), name=merge_name, members=members
    )
    merges: list[MergeGroup] = store.load_merges(cache_dir=settings.cache_dir)
    store.save_merges(cache_dir=settings.cache_dir, merges=[*merges, group])
    return reocr_document(settings=settings, name=merge_name, options=OcrOptions())


def validate_merge_selection(selected: list[Document]) -> None:
    """At least two distinct files, none of them already part of a merge."""
    if len(selected) < 2:
        raise ValueError("Select at least two files to merge")
    for doc in selected:
        if doc.is_merged or doc.merged_into:
            raise ValueError(f"{doc.name} is already part of a merge")
    if len({d.sha256 for d in selected}) != len(selected):
        raise ValueError("Identical files selected; merge distinct pages only")


def default_merge_name(selected: list[Document]) -> str:
    """'<first file stem> [+N pages]'."""
    return f"{selected[0].path.stem.strip()} [+{len(selected) - 1} pages]"


def remove_merge(settings: Settings, name: str) -> None:
    """Undo a merge; its member files become separate documents again."""
    merges: list[MergeGroup] = store.load_merges(cache_dir=settings.cache_dir)
    remaining: list[MergeGroup] = [m for m in merges if m.name != name]
    if len(remaining) == len(merges):
        raise KeyError(f"No merge named {name!r}")
    store.save_merges(cache_dir=settings.cache_dir, merges=remaining)


def verify_documents(
    settings: Settings,
    names: list[str],
    provider: str | None = None,
    progress: ProgressCallback = noop_progress,
) -> list[VerifyFailure]:
    """Verify the named documents with the VLM in parallel; persist successes, return failures."""
    targets: list[Document] = [d for d in scan_documents(settings=settings) if d.name in names]
    vlm: VlmProvider = build_provider(settings=settings, provider=provider)
    failures: list[VerifyFailure] = []
    with ThreadPoolExecutor(max_workers=VLM_WORKERS) as pool:
        futures: dict[Future[VlmVerification], Document] = {
            pool.submit(verify_document, document=doc, provider=vlm): doc for doc in targets
        }
        for index, future in enumerate(as_completed(futures), start=1):
            doc: Document = futures[future]
            progress(index, len(targets), doc.name)
            try:
                verification: VlmVerification = future.result()
            except Exception as error:  # noqa: BLE001 - report any provider/SDK error per file
                failures.append(
                    VerifyFailure(name=doc.name, error=f"{type(error).__name__}: {error}")
                )
                continue
            store.save_verification(
                cache_dir=settings.cache_dir, sha256=doc.sha256, verification=verification
            )
    return failures


def accept_verification(settings: Settings, document: Document) -> None:
    """Use the VLM result as the manual override for the document."""
    if document.verification is None:
        raise ValueError(f"{document.name} has not been verified yet")
    update_overrides(settings=settings, document=document, data=document.verification.data)


def update_overrides(
    settings: Settings,
    document: Document,
    data: InvoiceData | None = None,
    include: bool | None = None,
    clear_data: bool = False,
) -> None:
    """Change manual overrides; omitted arguments keep their current value."""
    current: Overrides = document.overrides
    updated: Overrides = Overrides(
        data=None if clear_data else (data or current.data),
        include=include if include is not None else current.include,
    )
    store.save_overrides(cache_dir=settings.cache_dir, sha256=document.sha256, overrides=updated)


def build_summary(settings: Settings) -> Summary:
    """Cost summary over the current state of all documents."""
    return summarize(documents=scan_documents(settings=settings))


def document_status(document: Document) -> str:
    """Short status label shown by the CLI and the UI."""
    if document.merged_into:
        return f"page of {document.merged_into}"
    if document.duplicate_of and not document.included:
        return f"duplicate of {document.duplicate_of}"
    if not document.included:
        return "excluded"
    if document.extraction is None:
        return "not extracted"
    if document.overrides.data is not None:
        return "manually set"
    return f"review: {'; '.join(document.issues)}" if document.issues else "ok"


def find_document(documents: list[Document], name: str) -> Document:
    """Look a document up by file name."""
    for doc in documents:
        if doc.name == name:
            return doc
    raise KeyError(f"No document named {name!r}")
