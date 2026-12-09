"""Unit tests for image preprocessing (whitening, deskew) and two-column reading order."""

from __future__ import annotations

import cv2
import numpy as np

from pdfwork.ocr_engine import OcrLine, sort_reading_order
from pdfwork.preprocess import (
    estimate_skew_angle,
    preprocess_page_image,
    rotate_image,
    whiten_page,
)


def _make_shadowed_page(width: int = 800, height: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a gray/unevenly shadowed scanned page with dark text-like strokes."""
    # Uneven lighting gradient from 140 (left shadow) to 215 (right side)
    xs = np.linspace(140.0, 215.0, width, dtype=np.float32)
    ys = np.linspace(-15.0, 15.0, height, dtype=np.float32)[:, None]
    bg = np.clip(xs[None, :] + ys, 120, 225).astype(np.uint8)
    page = np.stack([bg, bg, bg], axis=-1)

    text_mask = np.zeros((height, width), dtype=bool)
    for row_idx in range(10):
        y0 = 120 + row_idx * 75
        y1 = y0 + 20
        # Draw segmented dark "words" along the line
        for x0 in range(90, 680, 90):
            x1 = min(x0 + 68, 710)
            page[y0:y1, x0:x1] = (32, 32, 32)
            text_mask[y0:y1, x0:x1] = True

    return page, text_mask


def test_whiten_page_auto_and_strong_produce_white_bg_and_black_text() -> None:
    src, text_mask = _make_shadowed_page()
    bg_mask = ~text_mask

    for mode in ("auto", "strong"):
        out = whiten_page(src, mode=mode)
        assert out.shape == src.shape
        gray_out = cv2.cvtColor(out, cv2.COLOR_RGB2GRAY)

        bg_median = float(np.median(gray_out[bg_mask]))
        text_median = float(np.median(gray_out[text_mask]))

        assert bg_median >= 248.0, f"mode={mode} bg_median={bg_median}"
        assert text_median <= 45.0, f"mode={mode} text_median={text_median}"


def test_whiten_page_off_preserves_image() -> None:
    src, _ = _make_shadowed_page(200, 240)
    out = whiten_page(src, mode="off")
    assert np.array_equal(out, src)


def test_deskew_corrects_tilted_page_and_keeps_upright_page() -> None:
    src, _ = _make_shadowed_page(900, 1100)
    clean_straight = whiten_page(src, mode="auto")

    # Upright page should not be rotated
    assert estimate_skew_angle(clean_straight) == 0.0

    # Tilt by -4.0 degrees (clockwise); deskew should detect ~+4.0 degrees to straighten
    tilted = rotate_image(clean_straight, -4.0)
    est = estimate_skew_angle(tilted)
    assert abs(est - 4.0) <= 0.6, f"expected ~4.0 deg, got {est}"

    fixed, applied = preprocess_page_image(tilted, whiten_mode="auto", deskew=True)
    assert abs(applied - 4.0) <= 0.6
    residual = estimate_skew_angle(fixed)
    assert abs(residual) <= 0.5, f"residual skew too high: {residual}"


def test_sort_reading_order_two_column_with_title_and_footer() -> None:
    # Page width 1000: full-width title, two columns (left x=60..440, right x=540..920), footer
    raw = [
        OcrLine(box=(540, 220, 920, 250), text="R1", score=0.99),
        OcrLine(box=(60, 320, 440, 350), text="L3", score=0.99),
        OcrLine(box=(150, 60, 850, 100), text="TITLE", score=0.99),
        OcrLine(box=(540, 320, 920, 350), text="R3", score=0.99),
        OcrLine(box=(60, 220, 440, 250), text="L1", score=0.99),
        OcrLine(box=(540, 270, 920, 300), text="R2", score=0.99),
        OcrLine(box=(60, 270, 440, 300), text="L2", score=0.99),
        OcrLine(box=(200, 900, 800, 930), text="FOOTER", score=0.99),
    ]
    ordered = sort_reading_order(raw, page_width=1000.0)
    texts = [ln.text for ln in ordered]
    assert texts == ["TITLE", "L1", "L2", "L3", "R1", "R2", "R3", "FOOTER"]
