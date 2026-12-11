"""Typer CLI: every action available in the web UI is available here too."""

import subprocess
import sys
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress
from rich.table import Table

from invoices_manager import service
from invoices_manager.config import Settings, load_settings
from invoices_manager.models import Document, OcrOptions, Summary
from invoices_manager.summary import rate_label, summary_to_csv
from invoices_manager.text_extraction import PSM_MODES
from invoices_manager.vlm import PROVIDERS

WEB_APP_PATH: Path = Path(__file__).parent / "web" / "app.py"

app: typer.Typer = typer.Typer(help="Polish invoice extraction, verification and cost summary.")
console: Console = Console()


class SummaryFormat(StrEnum):
    """Output formats for the summary command."""

    TABLE = "table"
    JSON = "json"
    CSV = "csv"


@app.command()
def scan() -> None:
    """List documents in the data directory with their status."""
    print_documents(documents=service.scan_documents(settings=load_settings()))


@app.command()
def extract(
    force: Annotated[
        bool, typer.Option(help="Re-extract documents that are already cached.")
    ] = False,
) -> None:
    """Extract metadata (PDF text layer, else OpenCV + Tesseract OCR, then regex parsing)."""
    settings: Settings = load_settings()
    with Progress(console=console) as progress:
        task = progress.add_task("Extracting", total=None)

        def handle_progress(done: int, total: int, name: str) -> None:
            progress.update(task, completed=done, total=total, description=name[:40])

        documents: list[Document] = service.extract_all(
            settings=settings, force=force, progress=handle_progress
        )
    print_documents(documents=documents)


@app.command()
def dedup() -> None:
    """Show duplicate documents (identical files or the same invoice number from one seller)."""
    documents: list[Document] = service.scan_documents(settings=load_settings())
    duplicates: list[Document] = [d for d in documents if d.duplicate_of]
    table: Table = Table("Duplicate", "Original", "Counted")
    for doc in duplicates:
        table.add_row(doc.name, doc.duplicate_of or "", "yes" if doc.included else "no")
    console.print(table if duplicates else "No duplicates found.")


@app.command()
def verify(
    names: Annotated[list[str] | None, typer.Argument(help="File names to verify.")] = None,
    needs_review: Annotated[
        bool, typer.Option("--needs-review", help="Verify every document with issues.")
    ] = False,
    all_documents: Annotated[bool, typer.Option("--all", help="Verify every document.")] = False,
    provider: Annotated[
        str | None, typer.Option(help=f"VLM provider: {', '.join(PROVIDERS)} (default: env).")
    ] = None,
    accept: Annotated[bool, typer.Option(help="Store the VLM data as manual overrides.")] = False,
) -> None:
    """Verify extracted data with a vision language model (Anthropic API or Bedrock Converse)."""
    settings: Settings = load_settings()
    documents: list[Document] = service.scan_documents(settings=settings)
    selected: list[str] = select_names(
        documents=documents,
        names=names or [],
        needs_review=needs_review,
        all_documents=all_documents,
    )
    if not selected:
        console.print("Nothing to verify. Pass file names, --needs-review or --all.")
        raise typer.Exit(code=1)
    with Progress(console=console) as progress:
        task = progress.add_task("Verifying", total=len(selected))

        def handle_progress(done: int, total: int, name: str) -> None:
            progress.update(task, completed=done, description=name[:40])

        failures: list[service.VerifyFailure] = service.verify_documents(
            settings=settings, names=selected, provider=provider, progress=handle_progress
        )
    for failure in failures:
        console.print(f"[red]FAILED[/red] {failure.name}: {failure.error}")
    verified: list[Document] = [
        d
        for d in service.scan_documents(settings=settings)
        if d.name in selected and d.verification
    ]
    for doc in verified:
        print_verification(document=doc)
        if accept:
            service.accept_verification(settings=settings, document=doc)
    if accept:
        console.print(f"Accepted VLM data for {len(verified)} document(s).")


@app.command("accept")
def accept_command(name: Annotated[str, typer.Argument(help="File name.")]) -> None:
    """Use the last VLM verification result as manual overrides for a document."""
    settings: Settings = load_settings()
    doc: Document = service.find_document(
        documents=service.scan_documents(settings=settings), name=name
    )
    service.accept_verification(settings=settings, document=doc)
    console.print(f"Accepted VLM data for {name}.")


@app.command()
def include(
    name: Annotated[str, typer.Argument(help="File name.")],
    counted: Annotated[bool, typer.Option("--yes/--no", help="Count it in the summary.")] = True,
) -> None:
    """Force a document in or out of the summary (overrides duplicate detection)."""
    settings: Settings = load_settings()
    doc: Document = service.find_document(
        documents=service.scan_documents(settings=settings), name=name
    )
    service.update_overrides(settings=settings, document=doc, include=counted)
    console.print(f"{name}: {'counted' if counted else 'excluded'}.")


@app.command()
def merge(
    names: Annotated[list[str], typer.Argument(help="Files to merge, in page order.")],
    name: Annotated[str | None, typer.Option(help="Name of the merged invoice.")] = None,
) -> None:
    """Merge files (e.g. two photos of one invoice) into a single invoice and extract it."""
    try:
        merged: Document = service.create_merge(settings=load_settings(), names=names, name=name)
    except (ValueError, KeyError) as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=1) from error
    print_documents(documents=[merged])


@app.command()
def unmerge(name: Annotated[str, typer.Argument(help="Name of the merged invoice.")]) -> None:
    """Split a merged invoice back into its separate files."""
    try:
        service.remove_merge(settings=load_settings(), name=name)
    except KeyError as error:
        console.print(f"[red]{error}[/red]")
        raise typer.Exit(code=1) from error
    console.print(f"Unmerged {name}.")


@app.command()
def reocr(
    name: Annotated[str, typer.Argument(help="File or merged invoice name.")],
    psm: Annotated[
        int,
        typer.Option(
            help="Tesseract page segmentation: "
            + ", ".join(f"{k}={v}" for k, v in PSM_MODES.items())
        ),
    ] = 4,
    preprocess: Annotated[
        bool, typer.Option(help="OpenCV denoise + adaptive threshold before OCR.")
    ] = True,
    force_ocr: Annotated[
        bool, typer.Option(help="OCR PDFs even when they have a text layer.")
    ] = False,
) -> None:
    """Re-run OCR + parsing for one document with custom OCR options."""
    if psm not in PSM_MODES:
        console.print(f"[red]--psm must be one of {sorted(PSM_MODES)}[/red]")
        raise typer.Exit(code=1)
    options: OcrOptions = OcrOptions(psm=psm, preprocess=preprocess, force_ocr=force_ocr)
    document: Document = service.reocr_document(
        settings=load_settings(), name=name, options=options
    )
    print_documents(documents=[document])


@app.command()
def summary(
    output_format: Annotated[SummaryFormat, typer.Option("--format")] = SummaryFormat.TABLE,
    output: Annotated[Path | None, typer.Option(help="Write to a file instead of stdout.")] = None,
) -> None:
    """Grand total and per-buyer costs with net / VAT / gross per VAT rate."""
    result: Summary = service.build_summary(settings=load_settings())
    if output_format == SummaryFormat.TABLE:
        print_summary(result=result)
        return
    text: str = (
        result.model_dump_json(indent=2)
        if output_format == SummaryFormat.JSON
        else summary_to_csv(result=result)
    )
    if output is None:
        sys.stdout.write(text + "\n")
    else:
        output.write_text(text, encoding="utf-8")
        console.print(f"Written {output}")


@app.command()
def ui(port: Annotated[int, typer.Option(help="Port for the Streamlit server.")] = 8501) -> None:
    """Start the Streamlit web UI."""
    command: list[str] = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(WEB_APP_PATH),
        "--server.port",
        str(port),
        "--server.address",
        "localhost",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--client.toolbarMode",
        "minimal",  # hides Streamlit's "Deploy" (public Community Cloud) button
    ]
    console.print(f"Open http://localhost:{port}")
    raise typer.Exit(code=subprocess.call(command))


def select_names(
    documents: list[Document], names: list[str], needs_review: bool, all_documents: bool
) -> list[str]:
    """Resolve the verify command's selection flags into file names (duplicates skipped)."""
    if all_documents:
        return [d.name for d in documents if d.duplicate_of is None]
    if needs_review:
        return [
            d.name
            for d in documents
            if d.duplicate_of is None and (d.issues or d.extraction is None)
        ]
    known: set[str] = {d.name for d in documents}
    unknown: list[str] = [n for n in names if n not in known]
    if unknown:
        console.print(f"[red]Unknown file(s):[/red] {', '.join(unknown)}")
        raise typer.Exit(code=1)
    return names


def print_documents(documents: list[Document]) -> None:
    """Table of documents with the key extracted fields."""
    table: Table = Table("File", "Number", "Date", "Buyer", "Seller", "Gross", "Status")
    for doc in documents:
        data = doc.data
        table.add_row(
            doc.name[:40],
            (data.invoice_number or "") if data else "",
            str(data.issue_date or "") if data else "",
            (data.buyer_name or "") if data else "",
            (data.seller_name or "")[:30] if data else "",
            str(data.gross_total or "") if data else "",
            service.document_status(document=doc),
        )
    console.print(table)


def print_verification(document: Document) -> None:
    """Show where the VLM disagrees with the current data."""
    verification = document.verification
    if verification is None:
        return
    if not verification.diffs:
        console.print(f"[green]{document.name}[/green]: VLM agrees.")
        return
    table: Table = Table("Field", "Current", "VLM", title=document.name)
    for diff in verification.diffs:
        table.add_row(diff.field, diff.current, diff.vlm)
    console.print(table)
    if verification.notes:
        console.print(f"  notes: {verification.notes}")


def print_summary(result: Summary) -> None:
    """Rich tables for the grand total and each buyer."""
    for bucket in [result.grand_total, *result.per_buyer]:
        table: Table = Table(
            "VAT rate", "Net", "VAT", "Gross", title=f"{bucket.label} ({bucket.count} invoices)"
        )
        for line in bucket.by_rate:
            table.add_row(
                rate_label(rate=line.rate),
                f"{line.net:,.2f}",
                f"{line.vat:,.2f}",
                f"{line.gross:,.2f}",
            )
        table.add_row(
            "[bold]Total",
            f"[bold]{bucket.net:,.2f}",
            f"[bold]{bucket.vat:,.2f}",
            f"[bold]{bucket.gross:,.2f}",
        )
        console.print(table)
    if result.needs_review:
        flagged: str = ", ".join(result.needs_review)
        console.print(
            f"[yellow]Flagged for review ({len(result.needs_review)}):[/yellow] {flagged}"
        )
    if result.skipped_currency:
        console.print(f"[yellow]Skipped, not PLN:[/yellow] {', '.join(result.skipped_currency)}")
    if result.excluded:
        console.print(f"Excluded ({len(result.excluded)}): {', '.join(result.excluded)}")
