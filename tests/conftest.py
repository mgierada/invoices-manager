"""Shared fixtures."""

from pathlib import Path

import pytest

from invoices_manager.config import Settings


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Settings pointing at an empty temporary data and cache dir."""
    data_dir: Path = tmp_path / "data"
    data_dir.mkdir()
    return Settings(
        data_dir=data_dir,
        cache_dir=tmp_path / "cache",
        vlm_provider="anthropic",
        anthropic_model="claude-opus-5-5",
        bedrock_model_id="global.anthropic.claude-opus-5-5",
        aws_region="us-east-1",
        ocr_languages="pol+eng",
    )
