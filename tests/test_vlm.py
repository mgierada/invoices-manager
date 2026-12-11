"""Tests for the VLM layer: schema, mapping, diffing and the Bedrock Converse request."""

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import boto3
import pytest
from botocore.stub import Stubber
from factories import make_invoice, write_text_pdf

from invoices_manager.models import FieldDiff, InvoiceData
from invoices_manager.vlm.providers import (
    BedrockProvider,
    VlmError,
    anthropic_content_block,
)
from invoices_manager.vlm.schema import (
    DocumentInput,
    VlmInvoice,
    VlmVatRow,
    diff_invoices,
    load_document_input,
    strict_json_schema,
    to_invoice_data,
)

VLM_RESULT: VlmInvoice = VlmInvoice(
    invoice_number="FV 1/2026",
    issue_date="2026-11-05",
    seller_name="Testowa Firma",
    seller_nip="5260001246",
    buyer_name="Anna Kowalska",
    currency="PLN",
    is_correction=False,
    vat_rows=[VlmVatRow(rate="23", net=100.0, vat=23.0, gross=123.0)],
    gross_total=123.0,
    notes="",
)


def test_strict_schema_requires_all_fields_and_forbids_extras() -> None:
    schema: dict[str, Any] = strict_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(VlmInvoice.model_fields)
    row: dict[str, Any] = schema["$defs"]["VlmVatRow"]
    assert row["additionalProperties"] is False


def test_to_invoice_data_converts_money_and_dates() -> None:
    data: InvoiceData = to_invoice_data(result=VLM_RESULT)
    assert data.vat_rows[0].vat == Decimal("23.00")
    assert data.gross_total == Decimal("123.00")
    assert data.issue_date is not None
    assert data.issue_date.isoformat() == "2026-11-05"


def test_diff_invoices_reports_only_real_differences() -> None:
    current: InvoiceData = make_invoice(buyer="ANNA  kowalska")
    vlm: InvoiceData = make_invoice(buyer="Anna Kowalska", gross="246.00")
    diffs: list[FieldDiff] = diff_invoices(current=current, vlm=vlm)
    assert {d.field for d in diffs} == {"net_total", "vat_total", "gross_total", "vat_rows"}


def test_anthropic_content_block_for_pdf(tmp_path: Path) -> None:
    pdf: Path = tmp_path / "a.pdf"
    write_text_pdf(path=pdf, text="Faktura")
    block: Any = anthropic_content_block(document=load_document_input(path=pdf))
    assert block["type"] == "document"
    assert block["source"]["media_type"] == "application/pdf"


def test_bedrock_provider_sends_valid_converse_request(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Any = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    stubber: Stubber = Stubber(client)
    stubber.add_response("converse", converse_response(text=VLM_RESULT.model_dump_json()))
    stubber.activate()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    provider: BedrockProvider = BedrockProvider(model="model-id", region="us-east-1")
    document: DocumentInput = DocumentInput(kind="image", format="png", data=b"png-bytes")
    assert provider.extract(pages=[document, document]) == VLM_RESULT
    stubber.assert_no_pending_responses()


def test_bedrock_provider_raises_on_truncation(monkeypatch: pytest.MonkeyPatch) -> None:
    client: Any = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    stubber: Stubber = Stubber(client)
    stubber.add_response("converse", converse_response(text="{", stop_reason="max_tokens"))
    stubber.activate()
    monkeypatch.setattr(boto3, "client", lambda *args, **kwargs: client)
    provider: BedrockProvider = BedrockProvider(model="model-id", region="us-east-1")
    with pytest.raises(VlmError):
        provider.extract(pages=[DocumentInput(kind="pdf", format="pdf", data=b"%PDF")])


def converse_response(text: str, stop_reason: str = "end_turn") -> dict[str, Any]:
    """Minimal valid Converse response."""
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop_reason,
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }


def test_vlm_result_round_trips_through_json() -> None:
    assert VlmInvoice.model_validate(json.loads(VLM_RESULT.model_dump_json())) == VLM_RESULT
