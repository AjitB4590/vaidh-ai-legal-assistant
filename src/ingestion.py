"""Document ingestion: native PDF extraction, corruption detection, and EN/HI OCR fallback.

Uses PyMuPDF (`pymupdf`) for native text extraction and page rendering (no Poppler needed),
and EasyOCR (CPU mode) for English and Hindi Devanagari OCR fallback.
"""

from __future__ import annotations

import gc
import hashlib
import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pymupdf
from PIL import Image

logger = logging.getLogger(__name__)

# Devanagari Unicode ranges
_DEV_START = 0x0900
_DEV_END = 0x097F
# Dependent vowel signs (matras), virama/halant, and vowel-sign modifiers
# that cannot legitimately begin a Devanagari word.
_DEV_DEPENDENT_MATRAS = set(
    [chr(cp) for cp in range(0x093E, 0x094E)]
    + [chr(0x0901), chr(0x0902), chr(0x0903), chr(0x093C), chr(0x0962), chr(0x0963)]
)
_DEV_VIRAMA = "\u094d"
_DEV_WORD_RE = re.compile(r"[\u0900-\u097f]+")


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file's raw bytes."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_text_sha256(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 encoded text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_devanagari(ch: str) -> bool:
    cp = ord(ch)
    return _DEV_START <= cp <= _DEV_END


def assess_text_quality(text: str, language: str = "en", image_count: int = 0) -> Dict[str, Any]:
    """Assess extracted native PDF text to decide whether OCR fallback is required.

    Checks are purely linguistic/Unicode-based (never hardcoded to filenames):
    1. Missing or near-empty text layer (image-only scans).
    2. Unicode replacement characters (U+FFFD), private-use chars, or control garbage.
    3. Devanagari CMap corruption (illegal word-initial dependent matras, detached viramas).
    4. Script mismatch when Hindi is expected but almost no Devanagari is extracted.
    """
    stripped = text.strip()
    non_ws = sum(1 for ch in text if not ch.isspace())
    total_chars = len(text)

    reasons: List[str] = []
    if non_ws < 20:
        reasons.append(f"missing_or_tiny_text_layer (non_ws={non_ws}, images={image_count})")

    replacement_count = text.count("\ufffd")
    pua_count = sum(1 for ch in text if 0xE000 <= ord(ch) <= 0xF8FF)
    ctrl_count = sum(
        1 for ch in text if unicodedata.category(ch) == "Cc" and ch not in ("\n", "\r", "\t")
    )
    if total_chars > 0:
        rep_ratio = replacement_count / total_chars
        pua_ratio = pua_count / total_chars
        ctrl_ratio = ctrl_count / total_chars
        if rep_ratio > 0.01 or replacement_count >= 5:
            reasons.append(f"replacement_chars_detected (count={replacement_count})")
        if pua_ratio > 0.01 or pua_count >= 5:
            reasons.append(f"private_use_glyphs_detected (count={pua_count})")
        if ctrl_ratio > 0.02:
            reasons.append(f"excessive_control_chars (count={ctrl_count})")

    dev_chars = sum(1 for ch in text if _is_devanagari(ch))
    alpha_chars = sum(1 for ch in text if ch.isalpha())
    dev_ratio = (dev_chars / alpha_chars) if alpha_chars > 0 else 0.0

    illegal_initial_matra_count = 0
    detached_virama_count = 0
    dev_word_count = 0
    virama_count = text.count(_DEV_VIRAMA)

    if dev_chars >= 15:
        words = _DEV_WORD_RE.findall(text)
        dev_word_count = len(words)
        illegal_initial_matra_count = sum(
            1 for w in words if w and w[0] in _DEV_DEPENDENT_MATRAS
        )
        # In broken ToUnicode Devanagari PDFs, halants frequently detach before spaces.
        detached_virama_count = len(re.findall(r"\u094d\s+", text))

        initial_matra_ratio = (
            illegal_initial_matra_count / dev_word_count if dev_word_count > 0 else 0.0
        )
        detached_virama_ratio = (
            detached_virama_count / virama_count if virama_count > 0 else 0.0
        )

        if initial_matra_ratio >= 0.05:
            reasons.append(
                f"corrupted_devanagari_initial_matras "
                f"({illegal_initial_matra_count}/{dev_word_count} words = {initial_matra_ratio:.1%})"
            )
        if virama_count >= 5 and detached_virama_ratio >= 0.08:
            reasons.append(
                f"corrupted_devanagari_detached_virama "
                f"({detached_virama_count}/{virama_count} = {detached_virama_ratio:.1%})"
            )
    elif language == "hi" and non_ws >= 20 and dev_ratio < 0.15:
        reasons.append(f"hindi_script_missing_or_mojibake (dev_ratio={dev_ratio:.1%})")

    needs_ocr = len(reasons) > 0
    return {
        "needs_ocr": needs_ocr,
        "reasons": reasons,
        "char_count": total_chars,
        "non_ws_chars": non_ws,
        "image_count": image_count,
        "replacement_chars": replacement_count,
        "private_use_chars": pua_count,
        "control_chars": ctrl_count,
        "devanagari_chars": dev_chars,
        "devanagari_words": dev_word_count,
        "illegal_initial_matras": illegal_initial_matra_count,
        "virama_count": virama_count,
        "detached_viramas": detached_virama_count,
    }


def render_pdf_page_image(
    pdf_path: Path,
    page_number: int,
    output_path: Optional[Path] = None,
    dpi: int = 250,
) -> Image.Image:
    """Render a single 1-based physical PDF page to a PIL RGB Image."""
    with pymupdf.open(str(pdf_path)) as doc:
        if page_number < 1 or page_number > len(doc):
            raise IndexError(
                f"Requested page {page_number} out of range for {pdf_path.name} (1..{len(doc)})"
            )
        page = doc[page_number - 1]
        zoom = dpi / 72.0
        matrix = pymupdf.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(output_path)
    return img


def _group_easyocr_lines(results: List[Tuple[Any, str, float]]) -> str:
    """Sort EasyOCR detections into reading order (top-to-bottom lines, left-to-right tokens)."""
    items: List[Dict[str, Any]] = []
    for bbox, text, conf in results:
        clean = text.strip()
        if not clean:
            continue
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        y_min, y_max = min(ys), max(ys)
        items.append(
            {
                "text": clean,
                "x_min": min(xs),
                "x_max": max(xs),
                "y_mid": 0.5 * (y_min + y_max),
                "height": max(1.0, y_max - y_min),
                "conf": float(conf),
            }
        )
    if not items:
        return ""

    items.sort(key=lambda d: (d["y_mid"], d["x_min"]))
    lines: List[List[Dict[str, Any]]] = []
    for item in items:
        placed = False
        for line in reversed(lines):
            avg_y = sum(t["y_mid"] for t in line) / len(line)
            avg_h = sum(t["height"] for t in line) / len(line)
            if abs(item["y_mid"] - avg_y) <= 0.55 * max(avg_h, item["height"]):
                line.append(item)
                placed = True
                break
        if not placed:
            lines.append([item])

    rendered_lines: List[str] = []
    for line in lines:
        line.sort(key=lambda d: d["x_min"])
        rendered_lines.append(" ".join(t["text"] for t in line))
    return "\n".join(rendered_lines)


def _extract_with_easyocr(image: Image.Image, language: str = "en") -> Tuple[str, float, Dict[str, Any]]:
    """Run EasyOCR on CPU for English or Hindi+English and release memory afterwards."""
    import easyocr  # Imported lazily to keep startup & RAM usage low when OCR is unneeded.

    langs = ["hi", "en"] if language == "hi" else ["en"]
    arr = np.array(image)
    reader = None
    try:
        reader = easyocr.Reader(langs, gpu=False, verbose=False)
        raw = reader.readtext(arr, detail=1, paragraph=False)
        text = _group_easyocr_lines(raw)
        mean_conf = float(np.mean([r[2] for r in raw])) if raw else 0.0
        meta = {
            "engine": "easyocr",
            "languages": langs,
            "gpu": False,
            "detections": len(raw),
            "mean_confidence": round(mean_conf, 4),
        }
        return text, mean_conf, meta
    finally:
        if reader is not None:
            del reader
        gc.collect()


@dataclass
class ExtractedPage:
    """Structured extraction result for a single physical PDF page."""

    document_id: str
    version_id: str
    matter_id: Optional[str]
    scope: str
    source_file: str
    language: str
    page: int  # 1-based physical PDF viewer page number
    total_pages: int
    file_sha256: str
    native_text: str
    ocr_text: Optional[str]
    selected_text: str
    selected_method: str  # "native_pdf" | "ocr_easyocr"
    text_sha256: str
    offset_representation: str
    quality_check: Dict[str, Any]
    ocr_meta: Optional[Dict[str, Any]] = None
    page_image_path: Optional[str] = None
    synthetic: bool = False
    entities: List[Dict[str, Any]] = field(default_factory=list)
    negation_spans: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_pdf_page(
    pdf_path: Path,
    source_file_rel: str,
    page_number: int,
    document_id: str,
    version_id: str = "v1",
    matter_id: Optional[str] = None,
    scope: str = "shared_public",
    language: str = "en",
    synthetic: bool = False,
    page_image_dir: Optional[Path] = None,
    force_ocr: bool = False,
    ocr_dpi: int = 250,
    ocr_fn: Optional[Callable[[Image.Image, str], Tuple[str, float, Dict[str, Any]]]] = None,
) -> ExtractedPage:
    """Extract one 1-based physical page: native first, falling back to OCR if missing/corrupted."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    file_sha256 = compute_file_sha256(pdf_path)

    with pymupdf.open(str(pdf_path)) as doc:
        total_pages = len(doc)
        if page_number < 1 or page_number > total_pages:
            raise IndexError(
                f"Page {page_number} out of range for {pdf_path.name} (1..{total_pages})"
            )
        page_obj = doc[page_number - 1]
        native_text = page_obj.get_text("text")
        image_count = len(page_obj.get_images())

    # Render page preview image for visual verification in the UI
    saved_image_rel: Optional[str] = None
    rendered_img: Optional[Image.Image] = None
    if page_image_dir is not None:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", document_id)
        img_name = f"{safe_id}_{version_id}_p{page_number}.png"
        img_path = page_image_dir / img_name
        rendered_img = render_pdf_page_image(pdf_path, page_number, output_path=img_path, dpi=ocr_dpi)
        saved_image_rel = f"artifacts/page_images/{img_name}"

    quality = assess_text_quality(native_text, language=language, image_count=image_count)
    use_ocr = force_ocr or bool(quality["needs_ocr"])

    ocr_text: Optional[str] = None
    ocr_meta: Optional[Dict[str, Any]] = None
    selected_text = native_text
    selected_method = "native_pdf"
    offset_repr = "native_pdf_page_text"

    if use_ocr:
        reason_str = "forced_ocr" if (force_ocr and not quality["needs_ocr"]) else "; ".join(quality["reasons"])
        logger.info("OCR fallback triggered for %s p.%d (%s)", source_file_rel, page_number, reason_str)
        if rendered_img is None:
            rendered_img = render_pdf_page_image(pdf_path, page_number, dpi=ocr_dpi)
        runner = ocr_fn if ocr_fn is not None else _extract_with_easyocr
        ocr_text, _conf, ocr_meta = runner(rendered_img, language)
        selected_text = ocr_text
        selected_method = f"ocr_{ocr_meta.get('engine', 'unknown')}"
        offset_repr = f"{selected_method}_page_text"
    else:
        logger.info("Native PDF extraction accepted for %s p.%d (%d chars)", source_file_rel, page_number, len(native_text))

    return ExtractedPage(
        document_id=document_id,
        version_id=version_id,
        matter_id=matter_id,
        scope=scope,
        source_file=source_file_rel.replace("\\", "/"),
        language=language,
        page=page_number,
        total_pages=total_pages,
        file_sha256=file_sha256,
        native_text=native_text,
        ocr_text=ocr_text,
        selected_text=selected_text,
        selected_method=selected_method,
        text_sha256=compute_text_sha256(selected_text),
        offset_representation=offset_repr,
        quality_check=quality,
        ocr_meta=ocr_meta,
        page_image_path=saved_image_rel,
        synthetic=synthetic,
    )
