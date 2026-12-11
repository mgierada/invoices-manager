"""VLM providers: Anthropic Messages API and Amazon Bedrock Converse API."""

import base64
import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import anthropic
import boto3
from anthropic.types.beta import (
    BetaImageBlockParam,
    BetaMessageParam,
    BetaRequestDocumentBlockParam,
)

from invoices_manager.vlm.schema import (
    SYSTEM_PROMPT,
    DocumentInput,
    VlmInvoice,
    parse_vlm_json,
    strict_json_schema,
    user_prompt,
)

MAX_OUTPUT_TOKENS: int = 16000
ANTHROPIC_EFFORT: Literal["medium"] = "medium"
ANTHROPIC_FALLBACK_BETA: str = "server-side-fallback-2026-07-01"
ANTHROPIC_MEDIA_TYPES: dict[str, Literal["image/jpeg", "image/png"]] = {
    "jpeg": "image/jpeg",
    "png": "image/png",
}
BEDROCK_SCHEMA_NAME: str = "invoice"


class VlmError(RuntimeError):
    """The model refused, was truncated or returned unusable output."""


class VlmProvider(Protocol):
    """Anything that can read an invoice document into a VlmInvoice."""

    name: str
    model: str

    def extract(self, pages: list[DocumentInput]) -> VlmInvoice:
        """Read the document pages (one invoice) and return structured invoice data."""
        ...


@dataclass
class AnthropicProvider:
    """Claude via the Anthropic API (credentials: ANTHROPIC_API_KEY or `ant auth login`)."""

    model: str
    name: str = "anthropic"

    def extract(self, pages: list[DocumentInput]) -> VlmInvoice:
        """Send all pages in one message with structured output and adaptive thinking."""
        client: anthropic.Anthropic = anthropic.Anthropic()
        message: BetaMessageParam = {
            "role": "user",
            "content": [
                *(anthropic_content_block(document=page) for page in pages),
                {"type": "text", "text": user_prompt(page_count=len(pages))},
            ],
        }
        response = client.beta.messages.parse(
            model=self.model,
            max_tokens=MAX_OUTPUT_TOKENS,
            betas=[ANTHROPIC_FALLBACK_BETA],
            fallbacks="default",
            output_config={"effort": ANTHROPIC_EFFORT},
            system=SYSTEM_PROMPT,
            messages=[message],
            output_format=VlmInvoice,
        )
        if response.stop_reason in ("refusal", "max_tokens"):
            raise VlmError(f"Anthropic stopped with {response.stop_reason}")
        if response.parsed_output is None:
            raise VlmError("Anthropic returned no structured output")
        return response.parsed_output


@dataclass
class BedrockProvider:
    """Claude via Amazon Bedrock's Converse API (credentials: standard AWS chain)."""

    model: str
    region: str | None
    name: str = "bedrock"

    def extract(self, pages: list[DocumentInput]) -> VlmInvoice:
        """Send all pages in one message with a JSON-schema constrained text output."""
        client: Any = boto3.client("bedrock-runtime", region_name=self.region)
        response: dict[str, Any] = client.converse(
            modelId=self.model,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[
                {
                    "role": "user",
                    "content": [
                        *(
                            bedrock_content_block(document=page, index=index)
                            for index, page in enumerate(pages, start=1)
                        ),
                        {"text": user_prompt(page_count=len(pages))},
                    ],
                }
            ],
            inferenceConfig={"maxTokens": MAX_OUTPUT_TOKENS},
            outputConfig={
                "textFormat": {
                    "type": "json_schema",
                    "structure": {
                        "jsonSchema": {
                            "schema": json.dumps(strict_json_schema()),
                            "name": BEDROCK_SCHEMA_NAME,
                        }
                    },
                }
            },
        )
        stop_reason: str = response.get("stopReason", "")
        if stop_reason not in ("end_turn", "stop_sequence"):
            raise VlmError(f"Bedrock stopped with {stop_reason}")
        content: list[dict[str, Any]] = response["output"]["message"]["content"]
        text: str = "".join(block["text"] for block in content if "text" in block)
        return parse_vlm_json(text=text)


def anthropic_content_block(
    document: DocumentInput,
) -> BetaRequestDocumentBlockParam | BetaImageBlockParam:
    """Base64 document or image block for the Messages API."""
    encoded: str = base64.standard_b64encode(document.data).decode("ascii")
    if document.kind == "pdf":
        return {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": encoded},
        }
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": ANTHROPIC_MEDIA_TYPES[document.format],
            "data": encoded,
        },
    }


def bedrock_content_block(document: DocumentInput, index: int) -> dict[str, Any]:
    """Raw-bytes document or image block for the Converse API (document names must differ)."""
    if document.kind == "pdf":
        return {
            "document": {
                "format": "pdf",
                "name": f"invoice-part-{index}",
                "source": {"bytes": document.data},
            }
        }
    return {"image": {"format": document.format, "source": {"bytes": document.data}}}
