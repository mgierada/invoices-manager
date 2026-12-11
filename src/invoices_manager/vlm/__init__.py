"""Verification of extracted invoice data with a vision language model."""

from invoices_manager.config import Settings
from invoices_manager.models import Document, InvoiceData, VlmVerification
from invoices_manager.vlm.providers import (
    AnthropicProvider,
    BedrockProvider,
    VlmError,
    VlmProvider,
)
from invoices_manager.vlm.schema import (
    DocumentInput,
    VlmInvoice,
    diff_invoices,
    load_document_input,
    to_invoice_data,
)

PROVIDERS: tuple[str, ...] = ("anthropic", "bedrock")

__all__ = ["PROVIDERS", "VlmError", "VlmProvider", "build_provider", "verify_document"]


def build_provider(settings: Settings, provider: str | None = None) -> VlmProvider:
    """Create the configured (or explicitly requested) provider."""
    name: str = provider or settings.vlm_provider
    if name == "anthropic":
        return AnthropicProvider(model=settings.anthropic_model)
    if name == "bedrock":
        return BedrockProvider(model=settings.bedrock_model_id, region=settings.aws_region)
    raise ValueError(f"Unknown VLM provider {name!r}, expected one of {PROVIDERS}")


def verify_document(document: Document, provider: VlmProvider) -> VlmVerification:
    """Let the VLM read the document independently and diff it against the current data."""
    pages: list[DocumentInput] = [load_document_input(path=p) for p in document.page_paths]
    result: VlmInvoice = provider.extract(pages=pages)
    vlm_data: InvoiceData = to_invoice_data(result=result)
    return VlmVerification(
        provider=provider.name,
        model=provider.model,
        data=vlm_data,
        diffs=diff_invoices(current=document.data, vlm=vlm_data),
        notes=result.notes,
    )
