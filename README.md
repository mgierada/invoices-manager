# invoices-manager

Extract metadata from Polish invoices (PDFs and photos), deduplicate them, verify with a
vision language model, and summarise costs: grand total and per buyer (Nabywca), each split into
net / VAT / gross per VAT rate. Everything is available both from a Typer CLI and a Streamlit UI;
both call the same service layer (`src/invoices_manager/service.py`).

## Setup

```bash
make setup        # uv sync + brew install tesseract tesseract-lang (Polish OCR data)
make ui           # http://localhost:8501 (bound to localhost only)
```

## Workflow

| Step | UI | CLI / make |
|------|----|-----------|
| List files in `data/` with preview | *Documents* tab | `make scan` |
| Extract metadata | **1. Extract metadata** | `make extract` (`make extract-force` to redo) |
| Check duplicates | *Duplicates / excluded* filter | `make dedup` |
| Verify with a VLM | **Verify with VLM** (one doc) / **Verify all flagged** | `make verify` or `uv run invoices-manager verify 'Fv okap .pdf' --provider bedrock` |
| Accept VLM values | **Accept VLM values** | `uv run invoices-manager accept 'Fv okap .pdf'` (or `verify --accept`) |
| Merge an invoice split across files | *Merge files into one invoice* (pick files in page order) | `uv run invoices-manager merge part1.jpg part2.jpg --name "EL-DAR 10/2026"` |
| Undo a merge | **Unmerge** on the merged document | `uv run invoices-manager unmerge "EL-DAR 10/2026"` |
| Re-run OCR with other settings | *Re-run OCR* panel (segmentation mode, preprocessing, force OCR) | `uv run invoices-manager reocr "IMG_4977.PNG" --psm 11 --no-preprocess` |
| Fix fields by hand | edit form → **Save** | edit `.cache/invoices/<sha256>/overrides.json` |
| Force in/out of summary | **Count in summary** checkbox | `uv run invoices-manager include NAME --no` |
| Cost summary | **2. Build cost summary** (+ CSV/JSON download) | `make summary`, `make summary-csv`, `make summary-json` |

## How extraction works

1. **Text**: the PDF text layer via PyMuPDF (encrypted PDFs with an empty password work). Scans
   and photos are rendered at 300 dpi, cleaned up with OpenCV (grayscale, upscale, denoise,
   adaptive threshold) and OCR'd with Tesseract (`pol+eng`).
2. **Amounts**: layout independent. Every set of three nearby amounts is tested for
   `net + VAT = gross` with `VAT ≈ net × {23, 8, 5}%`; the largest match per rate is the VAT
   summary row. VAT exempt invoices (`zw`) fall back to the "do zapłaty" amount.
3. **Fields**: regexes for the invoice number, issue date (incl. "17 Października 2026"),
   seller, NIP (checksum validated) and buyer, tolerating labels printed before or after values.
4. **Buyers**: names seen cleanly on 2+ invoices are learned and searched for in every document,
   which fixes two-column "Sprzedawca / Nabywca" layouts and OCR noise. Add names explicitly with
   `KNOWN_BUYERS="Anna Kowalska,Jan Nowak"`.
5. **Validation**: missing fields, a VAT breakdown that disagrees with "do zapłaty", and
   correction invoices mark the document *needs review*. Saved manual overrides clear the flag.

**Merged invoices**: each file is OCR'd at full resolution and the texts are joined in page
order. The VLM gets all parts in one request, told that they form a single invoice. Member
files leave the list totals (status `page of …`). Reordering pages creates a new merge.
If a member file disappears from `data/`, the merge is ignored until it returns.

**Re-running OCR**: page segmentation `3` automatic, `4` single column (default), `6` uniform
block, `11` sparse text (good for receipts). Preprocessing (denoise + adaptive threshold) helps
on unevenly lit photos and can hurt on clean scans. The chosen options are remembered per
document, also for `make extract-force`. Manual edits keep overriding the new extraction.

**Deduplication**: identical files (SHA-256) and the same invoice number from the same seller NIP.
The first file by name is kept; the others are excluded unless you tick *Count in summary*.

**Correction invoices** (korekta) must carry the *difference* (negative when the amount
decreases). The parser cannot reliably tell, so they are always flagged: verify with the VLM or edit.

## VLM verification

The VLM reads the original PDF/image independently (it is not shown the parsed values) and the
app lists every field where it disagrees. Nothing changes until you accept.

| Variable | Default | |
|----------|---------|---|
| `VLM_PROVIDER` | `anthropic` | `anthropic` or `bedrock` |
| `ANTHROPIC_MODEL` | `claude-opus-5-5` | credentials: `ant auth login` or `ANTHROPIC_API_KEY` |
| `BEDROCK_MODEL_ID` | `global.anthropic.claude-opus-5-5` | check the exact ID/inference profile in your Bedrock console |
| `AWS_REGION` | – | Bedrock uses the standard AWS credential chain |

Anthropic requests use structured outputs (`messages.parse` with a pydantic schema), adaptive
thinking at `medium` effort and server-side refusal fallbacks (`fallbacks="default"`). Bedrock
uses the Converse API with `outputConfig.textFormat` JSON schema.

**Privacy**: verification uploads the invoice (names, addresses, NIPs, amounts) to the chosen
provider. Extraction itself is fully local.

## Where data is stored

Everything lives in `.cache/invoices/` (gitignored); `data/` is never modified.

```
.cache/invoices/
├── <sha256>/              # one folder per file content (or per merge id)
│   ├── extraction.json    # raw text, parsed fields, review issues, OCR options
│   ├── overrides.json     # manual edits / accepted VLM values + include flag
│   └── verification.json  # last VLM result and its diffs
└── merges.json            # merged invoices: name + ordered member hashes
```

Folders are keyed by content hash, so renaming a file keeps its state. `make clean-cache`
deletes everything, including manual edits.

## Other settings

| Variable | Default |
|----------|---------|
| `INVOICES_DATA_DIR` | `data` |
| `INVOICES_CACHE_DIR` | `.cache/invoices` |
| `OCR_LANGUAGES` | `pol+eng` |

Settings can live in `.envrc`, which the Makefile includes.

## Development

```bash
make check        # ruff format check, ruff lint, ty, pytest
```
