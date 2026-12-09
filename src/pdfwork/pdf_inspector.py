"""Inspect PDF pages to classify native text pages vs scanned image pages."""

from __future__ import annotations

import re

import pymupdf

_WHITESPACE_RE = re.compile(r"\s+")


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
