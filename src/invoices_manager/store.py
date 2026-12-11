"""JSON file cache keyed by the document's SHA-256, so identical files share state.

Layout: ``<cache_dir>/<sha256>/{extraction,overrides,verification}.json`` and
``<cache_dir>/merges.json`` for multi-file invoices. The data directory is never written to.
"""

import hashlib
from pathlib import Path

from pydantic import BaseModel, TypeAdapter

from invoices_manager.models import Extraction, MergeGroup, Overrides, VlmVerification

EXTRACTION_FILE: str = "extraction.json"
OVERRIDES_FILE: str = "overrides.json"
VERIFICATION_FILE: str = "verification.json"
MERGES_FILE: str = "merges.json"
HASH_CHUNK_BYTES: int = 1 << 20
MERGES_ADAPTER: TypeAdapter[list[MergeGroup]] = TypeAdapter(list[MergeGroup])


def file_sha256(path: Path) -> str:
    """SHA-256 of the file contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def merge_id(members: list[str]) -> str:
    """Stable id of a merge: hash of the ordered member hashes (reordering = new invoice)."""
    return hashlib.sha256(f"merge:{'|'.join(members)}".encode()).hexdigest()


def load_merges(cache_dir: Path) -> list[MergeGroup]:
    """All defined merges."""
    path: Path = cache_dir / MERGES_FILE
    if not path.exists():
        return []
    return MERGES_ADAPTER.validate_json(path.read_text(encoding="utf-8"))


def save_merges(cache_dir: Path, merges: list[MergeGroup]) -> None:
    """Persist all merges."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / MERGES_FILE).write_bytes(MERGES_ADAPTER.dump_json(merges, indent=2))


def load_extraction(cache_dir: Path, sha256: str) -> Extraction | None:
    """Cached extraction for a document, if any."""
    return read_model(path=cache_dir / sha256 / EXTRACTION_FILE, model=Extraction)


def load_overrides(cache_dir: Path, sha256: str) -> Overrides:
    """Manual overrides for a document (empty when none were saved)."""
    loaded: Overrides | None = read_model(path=cache_dir / sha256 / OVERRIDES_FILE, model=Overrides)
    return loaded or Overrides()


def load_verification(cache_dir: Path, sha256: str) -> VlmVerification | None:
    """Last VLM verification of a document, if any."""
    return read_model(path=cache_dir / sha256 / VERIFICATION_FILE, model=VlmVerification)


def save_extraction(cache_dir: Path, sha256: str, extraction: Extraction) -> None:
    """Persist the automatic extraction."""
    write_model(path=cache_dir / sha256 / EXTRACTION_FILE, value=extraction)


def save_overrides(cache_dir: Path, sha256: str, overrides: Overrides) -> None:
    """Persist manual overrides."""
    write_model(path=cache_dir / sha256 / OVERRIDES_FILE, value=overrides)


def save_verification(cache_dir: Path, sha256: str, verification: VlmVerification) -> None:
    """Persist the VLM verification result."""
    write_model(path=cache_dir / sha256 / VERIFICATION_FILE, value=verification)


def read_model[T: BaseModel](path: Path, model: type[T]) -> T | None:
    """Load a pydantic model from JSON, or None when the file does not exist."""
    if not path.exists():
        return None
    return model.model_validate_json(path.read_text(encoding="utf-8"))


def write_model(path: Path, value: BaseModel) -> None:
    """Write a pydantic model as pretty JSON (human-editable on purpose)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.model_dump_json(indent=2), encoding="utf-8")
