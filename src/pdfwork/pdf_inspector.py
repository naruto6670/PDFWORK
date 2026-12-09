"""Inspect PDF pages to classify native text pages vs scanned image pages."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pymupdf

_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True)
class SourceRasterInfo:
    """Properties of the dominant scan image on a PDF page, if any."""

    effective_dpi: float | None = None
    is_monochrome_1bit: bool = False


def inspect_page_raster_info(page: pymupdf.Page) -> SourceRasterInfo:
    """Inspect dominant full-page scan image resolution and bit-depth on ``page``.

    Used to avoid needlessly upscaling embedded background images beyond the source
    scan's real DPI, and to preserve 1-bit monochrome scans as compact 1-bit streams.
    """
    page_area = float(page.rect.width * page.rect.height)
    if page_area <= 0:
        return SourceRasterInfo()

    try:
        image_infos = page.get_image_info(xrefs=False)
    except Exception:
        return SourceRasterInfo()

    best_cov = 0.0
    best_info: dict | None = None
    for info in image_infos:
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        rect = pymupdf.Rect(bbox) & page.rect
        if rect.is_empty:
            continue
        cov = float(rect.width * rect.height) / page_area
        if cov > best_cov:
            best_cov = cov
            best_info = info

    if best_info is None or best_cov < 0.45:
        return SourceRasterInfo()

    rect = pymupdf.Rect(best_info["bbox"]) & page.rect
    w_px = float(best_info.get("width") or 0)
    h_px = float(best_info.get("height") or 0)
    eff_dpi: float | None = None
    if w_px > 0 and h_px > 0 and rect.width > 1 and rect.height > 1:
        dpi_x = w_px / (float(rect.width) / 72.0)
        dpi_y = h_px / (float(rect.height) / 72.0)
        eff_dpi = max(dpi_x, dpi_y)

    is_1bit = int(best_info.get("bpc") or 8) == 1
    return SourceRasterInfo(effective_dpi=eff_dpi, is_monochrome_1bit=is_1bit)


def extract_clean_text(page: pymupdf.Page) -> str:
    """Return page text with normalized whitespace."""
    raw = page.get_text("text") or ""
    return raw.strip()


def _max_image_coverage(page: pymupdf.Page) -> float:
    """Compute the largest single-image coverage ratio on the page (0.0 .. 1.0)."""
    page_area = float(page.rect.width * page.rect.height)
    if page_area <= 0:
        return 0.0

    max_cov = 0.0
    try:
        image_infos = page.get_image_info(xrefs=False)
    except Exception:
        image_infos = []

    for info in image_infos:
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        rect = pymupdf.Rect(bbox) & page.rect
        if rect.is_empty:
            continue
        cov = float(rect.width * rect.height) / page_area
        if cov > max_cov:
            max_cov = cov

    return min(max_cov, 1.0)


def is_native_text_page(page: pymupdf.Page, min_chars: int = 20) -> bool:
    """Determine whether a PDF page already contains usable native text.

    A page is treated as native when:
    - Non-whitespace character count >= ``min_chars``; AND
    - It is not a full-page scanned image accompanied only by tiny header/footer/watermark
      noise (e.g. a page number or short running header).
    """
    raw = page.get_text("text") or ""
    compact = _WHITESPACE_RE.sub("", raw)
    char_count = len(compact)

    if char_count < min_chars:
        return False

    # Guard against scanned pages that contain a huge background scan image plus
    # a short watermark, header, or page number.
    full_page_threshold = max(min_chars * 3, 60)
    if char_count < full_page_threshold:
        coverage = _max_image_coverage(page)
        if coverage >= 0.72:
            return False

    return True
