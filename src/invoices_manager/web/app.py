"""Streamlit UI. Run with `make ui` or `invoices-manager ui`.

Flow: documents from the data dir are listed with a preview -> "Extract metadata" ->
optional "Verify with VLM" / manual edits -> "Build cost summary".
All actions go through `invoices_manager.service`, the same layer the CLI uses.
"""

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import streamlit as st

from invoices_manager import service
from invoices_manager.config import Settings, load_settings
from invoices_manager.models import (
    CostBucket,
    Document,
    InvoiceData,
    OcrOptions,
    Summary,
    VatRow,
)
from invoices_manager.summary import rate_label, summary_to_csv
from invoices_manager.text_extraction import PSM_MODES, render_preview_pngs
from invoices_manager.vlm import PROVIDERS

FILTERS: tuple[str, ...] = ("All", "Needs review", "Duplicates / excluded", "OK")
SUMMARY_KEY: str = "summary"
DOCUMENT_KEY: str = "selected-document"
CENT: Decimal = Decimal("0.01")


@st.cache_data(show_spinner=False)
def cached_preview(path: str, modified: float) -> list[bytes]:
    """PNG previews, cached per file path and modification time."""
    return render_preview_pngs(path=Path(path))


def main() -> None:
    """Page entry point."""
    st.set_page_config(page_title="Invoices", layout="wide")
    settings: Settings = load_settings()
    provider: str = render_sidebar(settings=settings)
    documents: list[Document] = service.scan_documents(settings=settings)
    documents_tab, summary_tab = st.tabs(["Documents", "Cost summary"])
    with documents_tab:
        render_documents(settings=settings, documents=documents, provider=provider)
    with summary_tab:
        render_summary()


def render_sidebar(settings: Settings) -> str:
    """Pipeline buttons; returns the selected VLM provider."""
    st.sidebar.header("Pipeline")
    st.sidebar.caption(f"Data dir: `{settings.data_dir}`")
    force: bool = st.sidebar.checkbox("Re-extract already cached files", value=False)
    if st.sidebar.button("1. Extract metadata", type="primary", width="stretch"):
        handle_extract(settings=settings, force=force)
    default_index: int = (
        PROVIDERS.index(settings.vlm_provider) if settings.vlm_provider in PROVIDERS else 0
    )
    provider: str = st.sidebar.selectbox("VLM provider", PROVIDERS, index=default_index)
    if st.sidebar.button("Verify all flagged with VLM", width="stretch"):
        handle_verify_flagged(settings=settings, provider=provider)
    if st.sidebar.button("2. Build cost summary", type="primary", width="stretch"):
        st.session_state[SUMMARY_KEY] = service.build_summary(settings=settings)
        st.sidebar.success("Summary ready, see the 'Cost summary' tab.")
    return provider


def handle_extract(settings: Settings, force: bool) -> None:
    """Run extraction with a progress bar."""
    bar = st.sidebar.progress(0.0, text="Extracting…")

    def handle_progress(done: int, total: int, name: str) -> None:
        bar.progress(done / total, text=f"{done}/{total} {name}")

    service.extract_all(settings=settings, force=force, progress=handle_progress)
    st.session_state.pop(SUMMARY_KEY, None)
    st.rerun()


def handle_verify_flagged(settings: Settings, provider: str) -> None:
    """Verify every non-duplicate document that has issues."""
    names: list[str] = [
        d.name
        for d in service.scan_documents(settings=settings)
        if d.duplicate_of is None and d.issues
    ]
    if not names:
        st.sidebar.info("Nothing flagged.")
        return
    run_verification(settings=settings, names=names, provider=provider)


def run_verification(settings: Settings, names: list[str], provider: str) -> None:
    """Call the VLM for the given documents and report failures."""
    bar = st.sidebar.progress(0.0, text="Verifying…")

    def handle_progress(done: int, total: int, name: str) -> None:
        bar.progress(done / total, text=f"{done}/{total} {name}")

    failures: list[service.VerifyFailure] = service.verify_documents(
        settings=settings, names=names, provider=provider, progress=handle_progress
    )
    for failure in failures:
        st.sidebar.error(f"{failure.name}: {failure.error}")
    if not failures:
        st.rerun()


def render_documents(settings: Settings, documents: list[Document], provider: str) -> None:
    """Overview table plus a detail view of the selected document."""
    if not documents:
        st.info(f"No PDFs or images found in {settings.data_dir}.")
        return
    render_merge_panel(settings=settings, documents=documents)
    chosen_filter: str = st.radio("Show", FILTERS, horizontal=True)
    visible: list[Document] = [d for d in documents if matches_filter(d, chosen_filter)]
    st.dataframe(overview_rows(documents=visible), hide_index=True, width="stretch")
    if not visible:
        return
    names: list[str] = [d.name for d in visible]
    if st.session_state.get(DOCUMENT_KEY) not in names:
        st.session_state.pop(DOCUMENT_KEY, None)
    name: str = st.selectbox("Document", names, key=DOCUMENT_KEY)
    document: Document = service.find_document(documents=visible, name=name)
    preview_col, meta_col = st.columns([3, 2])
    with preview_col:
        render_preview(document=document)
    with meta_col:
        render_metadata(settings=settings, document=document, provider=provider)


def render_preview(document: Document) -> None:
    """All pages of the document, in order (merged invoices show every member file)."""
    pages: list[Path] = document.page_paths
    for index, page in enumerate(pages, start=1):
        if len(pages) > 1:
            st.caption(f"Part {index}/{len(pages)}: {page.name}")
        for png in cached_preview(path=str(page), modified=page.stat().st_mtime):
            st.image(png, width="stretch")


def render_merge_panel(settings: Settings, documents: list[Document]) -> None:
    """Pick files in page order and merge them into one invoice."""
    candidates: list[str] = [d.name for d in documents if not d.is_merged and not d.merged_into]
    with st.expander("Merge files into one invoice (e.g. an invoice photographed in 2 parts)"):
        picked: list[str] = st.multiselect(
            "Files, in page order (the order you pick them is the page order)", candidates
        )
        merge_name: str = st.text_input("Name (optional)", key="merge-name")
        if st.button("Merge", disabled=len(picked) < 2):
            handle_merge(settings=settings, names=picked, name=merge_name)


def handle_merge(settings: Settings, names: list[str], name: str) -> None:
    """Create the merge (OCR runs immediately) and select the new document."""
    try:
        with st.spinner("Merging and running OCR…"):
            merged: Document = service.create_merge(settings=settings, names=names, name=name)
    except (ValueError, KeyError) as error:
        st.error(str(error))
        return
    st.session_state[DOCUMENT_KEY] = merged.name
    st.session_state.pop(SUMMARY_KEY, None)
    st.rerun()


def matches_filter(document: Document, chosen: str) -> bool:
    """Whether a document is shown under the selected filter."""
    if chosen == "Needs review":
        return document.included and (bool(document.issues) or document.extraction is None)
    if chosen == "Duplicates / excluded":
        return not document.included
    if chosen == "OK":
        return document.included and not document.issues and document.extraction is not None
    return True


def overview_rows(documents: list[Document]) -> list[dict[str, Any]]:
    """Rows for the overview table."""
    return [
        {
            "file": d.name,
            "number": d.data.invoice_number if d.data else None,
            "date": d.data.issue_date if d.data else None,
            "buyer": d.data.buyer_name if d.data else None,
            "seller": d.data.seller_name if d.data else None,
            "gross": float(d.data.gross_total) if d.data and d.data.gross_total else None,
            "status": service.document_status(document=d),
        }
        for d in documents
    ]


def render_metadata(settings: Settings, document: Document, provider: str) -> None:
    """Status, editable fields, inclusion toggle and VLM verification for one document."""
    st.subheader(document.name)
    st.caption(f"Status: {service.document_status(document=document)}")
    for issue in document.issues:
        st.warning(issue)
    if document.extraction is None and not document.merged_into:
        st.info("Not extracted yet: click '1. Extract metadata'.")
    if document.merged_into:
        st.info(f"This file is a page of '{document.merged_into}'; select that document.")
        return
    if document.is_merged:
        render_merge_info(settings=settings, document=document)
    render_include_toggle(settings=settings, document=document)
    render_edit_form(settings=settings, document=document)
    render_reocr(settings=settings, document=document)
    render_verification(settings=settings, document=document, provider=provider)
    if document.extraction is not None:
        with st.expander(f"Raw text ({document.extraction.method})"):
            st.text(document.extraction.text)


def render_merge_info(settings: Settings, document: Document) -> None:
    """Pages of a merged invoice and the unmerge button."""
    st.caption("Merged from: " + " → ".join(p.name for p in document.page_paths))
    if st.button("Unmerge", key=f"unmerge-{document.sha256}"):
        service.remove_merge(settings=settings, name=document.name)
        st.session_state.pop(DOCUMENT_KEY, None)
        st.session_state.pop(SUMMARY_KEY, None)
        st.rerun()


def render_reocr(settings: Settings, document: Document) -> None:
    """Re-run OCR for this document with tunable options."""
    current: OcrOptions = document.extraction.ocr_options if document.extraction else OcrOptions()
    has_pdf: bool = any(p.suffix.lower() == ".pdf" for p in document.page_paths)
    key: str = document.sha256
    with st.expander("Re-run OCR"):
        psm: int = st.selectbox(
            "Page segmentation",
            list(PSM_MODES),
            index=list(PSM_MODES).index(current.psm) if current.psm in PSM_MODES else 1,
            format_func=lambda mode: f"{mode}: {PSM_MODES[mode]}",
            key=f"psm-{key}",
        )
        preprocess: bool = st.checkbox(
            "Denoise + adaptive threshold (turn off for clean scans / faint print)",
            value=current.preprocess,
            key=f"preprocess-{key}",
        )
        force_ocr: bool = st.checkbox(
            "OCR even if the PDF has a text layer",
            value=current.force_ocr,
            disabled=not has_pdf,
            key=f"force-{key}",
        )
        st.caption("Manual edits are kept; they still override the new extraction.")
        if st.button("Re-run OCR", key=f"reocr-{key}"):
            options: OcrOptions = OcrOptions(psm=psm, preprocess=preprocess, force_ocr=force_ocr)
            with st.spinner("Running OCR…"):
                service.reocr_document(settings=settings, name=document.name, options=options)
            st.session_state.pop(SUMMARY_KEY, None)
            st.rerun()


def render_include_toggle(settings: Settings, document: Document) -> None:
    """Checkbox overriding duplicate detection."""
    if document.duplicate_of:
        st.info(f"Duplicate of {document.duplicate_of}")
    counted: bool = st.checkbox(
        "Count in summary", value=document.included, key=f"include-{document.sha256}"
    )
    if counted != document.included:
        service.update_overrides(settings=settings, document=document, include=counted)
        st.rerun()


def render_edit_form(settings: Settings, document: Document) -> None:
    """Editable invoice fields saved as manual overrides."""
    data: InvoiceData = document.data or InvoiceData()
    key: str = document.sha256
    with st.form(key=f"edit-{key}"):
        number: str = st.text_input("Invoice number", value=data.invoice_number or "")
        issue_date: date | None = st.date_input("Issue date", value=data.issue_date)
        buyer: str = st.text_input("Buyer (Nabywca)", value=data.buyer_name or "")
        seller: str = st.text_input("Seller", value=data.seller_name or "")
        nip: str = st.text_input("Seller NIP", value=data.seller_nip or "")
        currency: str = st.text_input("Currency", value=data.currency)
        correction: bool = st.checkbox(
            "Correction invoice (amounts = difference)", value=data.is_correction
        )
        st.caption("VAT rows (rate: 23, 8, 5, 0, zw)")
        edited_rows: Any = st.data_editor(
            rows_to_records(rows=data.vat_rows), num_rows="dynamic", key=f"rows-{key}"
        )
        save_col, reset_col = st.columns(2)
        saved: bool = save_col.form_submit_button("Save", type="primary")
        reset: bool = reset_col.form_submit_button("Reset to automatic")
    if saved:
        rows: list[VatRow] = records_to_rows(records=edited_rows)
        updated: InvoiceData = InvoiceData(
            invoice_number=number or None,
            issue_date=issue_date,
            seller_name=seller or None,
            seller_nip=nip or None,
            buyer_name=buyer or None,
            currency=currency or "PLN",
            is_correction=correction,
            vat_rows=rows,
            net_total=sum((r.net for r in rows), Decimal("0.00")) if rows else None,
            vat_total=sum((r.vat for r in rows), Decimal("0.00")) if rows else None,
            gross_total=sum((r.gross for r in rows), Decimal("0.00")) if rows else data.gross_total,
        )
        service.update_overrides(settings=settings, document=document, data=updated)
        st.rerun()
    if reset:
        service.update_overrides(settings=settings, document=document, clear_data=True)
        st.rerun()


def rows_to_records(rows: list[VatRow]) -> list[dict[str, Any]]:
    """VAT rows as plain records for st.data_editor."""
    if not rows:
        return [{"rate": "23", "net": 0.0, "vat": 0.0, "gross": 0.0}]
    return [
        {"rate": r.rate, "net": float(r.net), "vat": float(r.vat), "gross": float(r.gross)}
        for r in rows
    ]


def records_to_rows(records: Any) -> list[VatRow]:
    """Edited records back to VAT rows; all-zero rows are dropped."""
    items: list[dict[str, Any]] = (
        records.to_dict("records") if hasattr(records, "to_dict") else list(records)
    )
    rows: list[VatRow] = [
        VatRow(
            rate=str(item.get("rate") or "").strip().rstrip("%"),
            net=to_money(value=item.get("net")),
            vat=to_money(value=item.get("vat")),
            gross=to_money(value=item.get("gross")),
        )
        for item in items
    ]
    return [r for r in rows if r.rate and (r.net or r.vat or r.gross)]


def to_money(value: Any) -> Decimal:
    """Editor cell to Decimal cents (empty cells become 0)."""
    if value is None or value == "":
        return Decimal("0.00")
    return Decimal(str(value)).quantize(CENT)


def render_verification(settings: Settings, document: Document, provider: str) -> None:
    """VLM button, disagreements and the accept button."""
    if st.button(f"Verify with VLM ({provider})", key=f"verify-{document.sha256}"):
        with st.spinner("Asking the VLM…"):
            run_verification(settings=settings, names=[document.name], provider=provider)
    verification = document.verification
    if verification is None:
        return
    st.caption(f"Last verification: {verification.provider} / {verification.model}")
    if verification.notes:
        st.info(verification.notes)
    if not verification.diffs:
        st.success("VLM agrees with the current data.")
        return
    st.dataframe([d.model_dump() for d in verification.diffs], hide_index=True, width="stretch")
    if st.button("Accept VLM values", key=f"accept-{document.sha256}"):
        service.accept_verification(settings=settings, document=document)
        st.rerun()


def render_summary() -> None:
    """Summary built by the '2. Build cost summary' button."""
    result: Summary | None = st.session_state.get(SUMMARY_KEY)
    if result is None:
        st.info("Click '2. Build cost summary' in the sidebar.")
        return
    grand = result.grand_total
    net_col, vat_col, gross_col, count_col = st.columns(4)
    net_col.metric("Net", money(value=grand.net))
    vat_col.metric("VAT", money(value=grand.vat))
    gross_col.metric("Gross", money(value=grand.gross))
    count_col.metric("Invoices", grand.count)
    for bucket in [grand, *result.per_buyer]:
        st.subheader(f"{bucket.label}: {money(value=bucket.gross)} gross ({bucket.count} invoices)")
        st.dataframe(bucket_rows(bucket=bucket), hide_index=True, width="stretch")
    if result.needs_review:
        st.warning(f"Counted but flagged for review: {', '.join(result.needs_review)}")
    if result.skipped_currency:
        st.warning(f"Skipped (not PLN): {', '.join(result.skipped_currency)}")
    if result.excluded:
        st.caption(f"Excluded: {', '.join(result.excluded)}")
    csv_col, json_col = st.columns(2)
    csv_col.download_button("Download CSV", summary_to_csv(result=result), "summary.csv")
    json_col.download_button("Download JSON", result.model_dump_json(indent=2), "summary.json")


def bucket_rows(bucket: CostBucket) -> list[dict[str, str]]:
    """Per-rate lines plus a total line."""
    lines: list[dict[str, str]] = [
        {
            "VAT rate": rate_label(rate=r.rate),
            "net": money(value=r.net),
            "VAT": money(value=r.vat),
            "gross": money(value=r.gross),
        }
        for r in bucket.by_rate
    ]
    lines.append(
        {
            "VAT rate": "Total",
            "net": money(value=bucket.net),
            "VAT": money(value=bucket.vat),
            "gross": money(value=bucket.gross),
        }
    )
    return lines


def money(value: Decimal) -> str:
    """Polish style amount: 12 345,67 zł."""
    return f"{value:,.2f} zł".replace(",", " ").replace(".", ",")


main()
