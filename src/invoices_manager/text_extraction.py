"""Getting raw text out of PDFs and images: PDF text layer first, OpenCV + Tesseract OCR second."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pytesseract

from invoices_manager.models import ExtractionMethod, OcrOptions

MIN_TEXT_LAYER_CHARS: int = 50
OCR_DPI: int = 300
MIN_OCR_WIDTH_PX: int = 1800
PREVIEW_DPI: int = 110
PAGE_SEPARATOR: str = "\n\n"
PSM_MODES: dict[int, str] = {
    3: "automatic layout",
    4: "single column (default)",
    6: "uniform block of text",
    11: "sparse text (receipts, scattered labels)",
}


@dataclass(frozen=True)
class RawText:
    """Raw document text and the method used to obtain it."""

    text: str
    method: ExtractionMethod


def extract_text(paths: list[Path], ocr_languages: str, options: OcrOptions) -> RawText:
    """Text of a (possibly multi-file) document, pages joined in order."""
    pages: list[RawText] = [
        extract_page_text(path=path, ocr_languages=ocr_languages, options=options) for path in paths
    ]
    ocr_used: bool = any(page.method == ExtractionMethod.OCR for page in pages)
    return RawText(
        text=PAGE_SEPARATOR.join(page.text for page in pages),
        method=ExtractionMethod.OCR if ocr_used else ExtractionMethod.PDF_TEXT,
    )


def extract_page_text(path: Path, ocr_languages: str, options: OcrOptions) -> RawText:
    """Text of one file: the PDF text layer when usable, OCR otherwise."""
    if path.suffix.lower() == ".pdf":
        if not options.force_ocr:
            text: str = read_pdf_text_layer(path=path)
            if len(text.strip()) >= MIN_TEXT_LAYER_CHARS:
                return RawText(text=text, method=ExtractionMethod.PDF_TEXT)
        images: list[np.ndarray] = render_pdf_pages(path=path, dpi=OCR_DPI)
    else:
        images = [load_image(path=path)]
    ocr_text: str = "\n".join(
        ocr_image(image=img, languages=ocr_languages, options=options) for img in images
    )
    return RawText(text=ocr_text, method=ExtractionMethod.OCR)


def read_pdf_text_layer(path: Path) -> str:
    """Read embedded text from all pages (encrypted PDFs with an empty password work too)."""
    with pymupdf.open(path) as doc:
        return "\n".join(page.get_text() for page in doc)


def render_pdf_pages(path: Path, dpi: int) -> list[np.ndarray]:
    """Render every PDF page to a BGR image."""
    with pymupdf.open(path) as doc:
        return [pixmap_to_bgr(pix=page.get_pixmap(dpi=dpi)) for page in doc]


def render_preview_pngs(path: Path) -> list[bytes]:
    """Render PDF pages (or read the image) as PNG bytes for display in the UI."""
    if path.suffix.lower() != ".pdf":
        return [path.read_bytes()]
    with pymupdf.open(path) as doc:
        return [page.get_pixmap(dpi=PREVIEW_DPI).tobytes("png") for page in doc]


def pixmap_to_bgr(pix: pymupdf.Pixmap) -> np.ndarray:
    """Convert a PyMuPDF pixmap into an OpenCV BGR array."""
    array: np.ndarray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    if pix.n == 4:
        return cv2.cvtColor(array, cv2.COLOR_RGBA2BGR)
    if pix.n == 1:
        return cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


def load_image(path: Path) -> np.ndarray:
    """Load an image file, tolerating non-ASCII paths."""
    raw: np.ndarray = np.fromfile(path, dtype=np.uint8)
    image: np.ndarray | None = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image


def ocr_image(image: np.ndarray, languages: str, options: OcrOptions) -> str:
    """Prepare the image with OpenCV and run Tesseract on it."""
    gray: np.ndarray = to_upscaled_gray(image=image)
    prepared: np.ndarray = binarize(gray=gray) if options.preprocess else gray
    config: str = f"--oem 1 --psm {options.psm}"
    return pytesseract.image_to_string(prepared, lang=languages, config=config)


def to_upscaled_gray(image: np.ndarray) -> np.ndarray:
    """Grayscale, upscaling small images so Tesseract sees large enough glyphs."""
    gray: np.ndarray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if gray.shape[1] >= MIN_OCR_WIDTH_PX:
        return gray
    scale: float = MIN_OCR_WIDTH_PX / gray.shape[1]
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def binarize(gray: np.ndarray) -> np.ndarray:
    """Denoise and adaptive-threshold; helps on photos with uneven lighting."""
    denoised: np.ndarray = cv2.fastNlMeansDenoising(gray, h=10)
    return cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 15
    )
