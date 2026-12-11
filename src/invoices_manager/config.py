"""Runtime settings, read from environment variables (see README for the full list)."""

import os
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_SUFFIXES: frozenset[str] = frozenset({".pdf", ".jpg", ".jpeg", ".png"})


@dataclass(frozen=True)
class Settings:
    """Application settings."""

    data_dir: Path
    cache_dir: Path
    vlm_provider: str
    anthropic_model: str
    bedrock_model_id: str
    aws_region: str | None
    ocr_languages: str


def load_settings() -> Settings:
    """Build settings from the environment, falling back to sensible defaults."""
    return Settings(
        data_dir=Path(os.environ.get("INVOICES_DATA_DIR", "data")),
        cache_dir=Path(os.environ.get("INVOICES_CACHE_DIR", ".cache/invoices")),
        vlm_provider=os.environ.get("VLM_PROVIDER", "anthropic"),
        anthropic_model=os.environ.get("ANTHROPIC_MODEL", "claude-opus-5-5"),
        bedrock_model_id=os.environ.get("BEDROCK_MODEL_ID", "global.anthropic.claude-opus-5-5"),
        aws_region=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION"),
        ocr_languages=os.environ.get("OCR_LANGUAGES", "pol+eng"),
    )
