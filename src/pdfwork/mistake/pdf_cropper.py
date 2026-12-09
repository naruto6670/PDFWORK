"""PDF whitened preview rendering, multi-box cross-page cropping, paste ingest, and auto question split."""

from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pymupdf
from PIL import Image

from pdfwork.ocr_engine import OcrLine, lines_to_text, recognize_image
from pdfwork.preprocess import whiten_page

_QUESTION_START_RE = re.compile(
    r"^\s*(?:"
    r"\d{1,3}\s*[\.、\)）]"
    r"|[\(（]\s*\d{1,2}\s*[\)）]"
    r"|例\s*\d{1,2}"
    r"|【?\s*(?:题|例|练习|习题|解)\s*\d{1,2}\s*】?"
    r"|[一二三四五六七八九十]{1,2}\s*、"
    r"|(?:Question|Problem|Ex\.?)\s*\d{1,3}"
    r")",
    re.IGNORECASE,
)


def get_pdf_page_count(pdf_path: Path) -> int:
    with pymupdf.open(str(pdf_path)) as doc:
        return len(doc)


def _needs_whitening(rgb: np.ndarray) -> bool:
    """Skip whitening when a page is already clean pure-white native vector output."""
    sample = rgb[::4, ::4]
    p80 = float(np.percentile(sample, 80))
    return p80 < 246.0


def _trim_white_borders(rgb: np.ndarray, pad: int = 12, threshold: int = 242) -> np.ndarray:
    """Trim redundant outer pure-white margins while preserving clean padding."""
    gray = rgb.mean(axis=2) if rgb.ndim == 3 else rgb
    ys, xs = np.nonzero(gray < threshold)
    if len(xs) == 0 or len(ys) == 0:
        return rgb
    h, w = rgb.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    return rgb[y0:y1, x0:x1]


def _encode_png(rgb: np.ndarray) -> bytes:
    if rgb.ndim == 3 and np.array_equal(rgb[:, :, 0], rgb[:, :, 1]) and np.array_equal(
        rgb[:, :, 1], rgb[:, :, 2]
    ):
        pil = Image.fromarray(rgb[:, :, 0], mode="L")
    elif rgb.ndim == 2:
        pil = Image.fromarray(rgb, mode="L")
    else:
        pil = Image.fromarray(rgb[:, :, :3], mode="RGB")
    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _stitch_vertical(crops: Sequence[np.ndarray], gap: int = 16) -> np.ndarray:
    """Vertically stitch one or more RGB crops onto a crisp pure-white canvas."""
    if len(crops) == 1:
        return crops[0]
    max_w = max(c.shape[1] for c in crops)
    total_h = sum(c.shape[0] for c in crops) + gap * (len(crops) - 1)
    canvas = np.full((total_h, max_w, 3), 255, dtype=np.uint8)
    y = 0
    for idx, c in enumerate(crops):
        ch, cw = c.shape[:2]
        if c.ndim == 2:
            c3 = np.stack([c, c, c], axis=-1)
        else:
            c3 = c[:, :, :3]
        canvas[y : y + ch, 0:cw] = c3
        y += ch
        if idx < len(crops) - 1:
            # Subtle hairline divider between stitched multi-box/cross-page segments
            mid = y + gap // 2
            canvas[mid : mid + 1, 16 : max(17, max_w - 16)] = 232
            y += gap
    return canvas


def render_preview_png(
    pdf_path: Path,
    page_index: int,
    cache_dir: Path,
    *,
    dpi: int = 150,
    whiten: bool = True,
) -> bytes:
    """Render a PDF page as a cached white-background PNG for smooth browser browsing."""
    st = pdf_path.stat()
    key_raw = f"{pdf_path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{page_index}|{dpi}|{int(whiten)}"
    cache_key = hashlib.sha1(key_raw.encode("utf-8")).hexdigest()[:20]
    cache_file = cache_dir / f"prev_{cache_key}.png"
    if cache_file.is_file():
        return cache_file.read_bytes()

    with pymupdf.open(str(pdf_path)) as doc:
        if page_index < 0 or page_index >= len(doc):
            raise IndexError(f"页码超出范围: {page_index + 1} / {len(doc)}")
        page = doc[page_index]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()

    if whiten and _needs_whitening(rgb):
        rgb = whiten_page(rgb, mode="auto")

    png_bytes = _encode_png(rgb)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_bytes(png_bytes)
    return png_bytes


def crop_and_stitch_regions(
    pdf_path: Path,
    regions: Sequence[dict[str, Any]],
    *,
    dpi: int = 240,
    whiten: bool = True,
    run_ocr: bool = True,
) -> tuple[bytes, str, list[int]]:
    """Crop one or more normalized regions (even across multiple pages), whiten, stitch, and OCR.

    Each region dict contains ``page`` (0-based), ``x0``, ``y0``, ``x1``, ``y1`` in ``[0.0, 1.0]``.
    Returns ``(png_bytes, extracted_text, 1_based_source_pages)``.
    """
    if not regions:
        raise ValueError("至少需要框选一个区域")

    crops: list[np.ndarray] = []
    text_parts: list[str] = []
    source_pages: set[int] = set()

    with pymupdf.open(str(pdf_path)) as doc:
        for reg in regions:
            p_idx = int(reg["page"])
            if p_idx < 0 or p_idx >= len(doc):
                raise IndexError(f"页码超出范围: {p_idx + 1}")
            source_pages.add(p_idx + 1)

            page = doc[p_idx]
            pw, ph = float(page.rect.width), float(page.rect.height)
            x0 = max(0.0, min(1.0, float(reg["x0"])))
            y0 = max(0.0, min(1.0, float(reg["y0"])))
            x1 = max(0.0, min(1.0, float(reg["x1"])))
            y1 = max(0.0, min(1.0, float(reg["y1"])))
            if x1 <= x0 + 0.005 or y1 <= y0 + 0.005:
                continue

            clip = pymupdf.Rect(x0 * pw, y0 * ph, x1 * pw, y1 * ph)
            pix = page.get_pixmap(dpi=dpi, clip=clip, alpha=False)
            rgb = (
                np.frombuffer(pix.samples, dtype=np.uint8)
                .reshape(pix.height, pix.width, pix.n)
                .copy()
            )
            if whiten and _needs_whitening(rgb):
                rgb = whiten_page(rgb, mode="auto")
            rgb = _trim_white_borders(rgb, pad=12)
            crops.append(rgb)

            # Fast path: use embedded native PDF text if present; otherwise run local RapidOCR
            native_txt = (page.get_text("text", clip=clip) or "").strip()
            if len(re.sub(r"\s+", "", native_txt)) >= 6:
                text_parts.append(native_txt)
            elif run_ocr:
                ocr_lines = recognize_image(rgb)
                ocr_txt = lines_to_text(ocr_lines).strip()
                if ocr_txt:
                    text_parts.append(ocr_txt)

    if not crops:
        raise ValueError("所选框区域过小，请重新拖拽框选")

    stitched = _stitch_vertical(crops, gap=16)
    png_bytes = _encode_png(stitched)
    combined_text = "\n\n".join(p for p in text_parts if p)
    return png_bytes, combined_text, sorted(source_pages)


def ingest_image_bytes(
    raw_bytes: bytes,
    *,
    whiten: bool = True,
    run_ocr: bool = True,
) -> tuple[bytes, str]:
    """Process a pasted screenshot or phone photo into a clean white-bg PNG + OCR text."""
    pil = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    rgb = np.array(pil, dtype=np.uint8)
    if whiten and _needs_whitening(rgb):
        rgb = whiten_page(rgb, mode="auto")
    rgb = _trim_white_borders(rgb, pad=12)

    extracted = ""
    if run_ocr:
        lines = recognize_image(rgb)
        extracted = lines_to_text(lines).strip()

    return _encode_png(rgb), extracted


def _group_lines_into_questions(
    lines: Sequence[OcrLine],
    img_w: float,
    img_h: float,
) -> list[dict[str, Any]]:
    """Segment ordered OCR lines into candidate question bounding boxes."""
    if not lines:
        return []

    groups: list[list[OcrLine]] = []
    current: list[OcrLine] = []

    for ln in lines:
        is_start = bool(_QUESTION_START_RE.match(ln.text))
        # Also break when jumping to a new column (y drops significantly upward)
        col_jump = bool(current) and (ln.cy < current[-1].cy - max(current[-1].height, 14.0) * 2.5)
        if (is_start or col_jump) and current:
            groups.append(current)
            current = [ln]
        else:
            current.append(ln)
    if current:
        groups.append(current)

    blocks: list[dict[str, Any]] = []
    pad_x = img_w * 0.015
    pad_y = img_h * 0.008

    for idx, grp in enumerate(groups):
        gx0 = max(0.0, min(item.box[0] for item in grp) - pad_x)
        gy0 = max(0.0, min(item.box[1] for item in grp) - pad_y)
        gx1 = min(img_w, max(item.box[2] for item in grp) + pad_x)
        gy1 = min(img_h, max(item.box[3] for item in grp) + pad_y)

        # Extend slightly downward toward next block in same column to include diagrams/blanks
        if idx + 1 < len(groups):
            nxt = groups[idx + 1]
            ny0 = min(item.box[1] for item in nxt)
            nx0 = min(item.box[0] for item in nxt)
            nx1 = max(item.box[2] for item in nxt)
            same_col = not (nx0 > gx1 or nx1 < gx0)
            if same_col and ny0 > gy1:
                gy1 = min(ny0 - pad_y * 0.5, max(gy1, ny0 - pad_y))

        preview = " ".join(item.text for item in grp[:2])[:60]
        m = _QUESTION_START_RE.match(grp[0].text)
        label = m.group(0).strip() if m else f"区块 {idx + 1}"

        blocks.append(
            {
                "label": label,
                "preview": preview,
                "x0": round(gx0 / img_w, 4),
                "y0": round(gy0 / img_h, 4),
                "x1": round(gx1 / img_w, 4),
                "y1": round(gy1 / img_h, 4),
            }
        )
    return blocks


def detect_question_blocks(
    pdf_path: Path,
    page_index: int,
    *,
    dpi: int = 180,
) -> list[dict[str, Any]]:
    """Detect candidate question rectangles on a PDF page to assist one-click cropping."""
    with pymupdf.open(str(pdf_path)) as doc:
        if page_index < 0 or page_index >= len(doc):
            raise IndexError(f"页码超出范围: {page_index + 1}")
        page = doc[page_index]
        pix = page.get_pixmap(dpi=dpi, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n).copy()

    if _needs_whitening(rgb):
        rgb = whiten_page(rgb, mode="auto")

    lines = recognize_image(rgb, sort_order=True)
    return _group_lines_into_questions(lines, float(rgb.shape[1]), float(rgb.shape[0]))
