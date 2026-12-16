"""PDF reconstruction builder supporting layered (white-bg + hidden text) and pure vector modes."""

from __future__ import annotations

import io
import os
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pymupdf
from PIL import Image

from pdfwork.ocr_engine import OcrLine

_FONT_CANDIDATES = (
    "msyh.ttc",
    "simhei.ttf",
    "simsun.ttc",
    "NotoSansSC-VF.ttf",
    "NotoSansCJK-Regular.ttc",
    "DroidSansFallbackFull.ttf",
)


@lru_cache(maxsize=1)
def resolve_cjk_font_path() -> Path | None:
    """Locate an installed CJK TrueType/OpenType font on Windows (or common Linux paths)."""
    search_dirs: list[Path] = []
    win_dir = os.environ.get("WINDIR") or r"C:\Windows"
    search_dirs.append(Path(win_dir) / "Fonts")

    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        search_dirs.append(Path(local_app) / "Microsoft" / "Windows" / "Fonts")

    search_dirs.extend(
        [
            Path("/usr/share/fonts/opentype/noto"),
            Path("/usr/share/fonts/truetype/noto"),
            Path("/usr/share/fonts/truetype/wqy"),
            Path("/usr/share/fonts/truetype/droid"),
        ]
    )

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for filename in _FONT_CANDIDATES:
            candidate = directory / filename
            if candidate.is_file():
                return candidate
    return None


def _quantize_gray(gray: np.ndarray, levels: int) -> np.ndarray:
    """Quantize 8-bit grayscale into ``levels`` evenly spaced anti-aliased tones."""
    if levels <= 2:
        return np.where(gray > 180, 255, 0).astype(np.uint8)
    step = 255.0 / float(levels - 1)
    return np.clip(np.round(gray.astype(np.float32) / step) * step, 0.0, 255.0).astype(np.uint8)


def _encode_image_bytes(
    image: np.ndarray,
    *,
    prefer_lossless: bool = True,
    monochrome_1bit: bool = False,
    gray_levels: int = 8,
    jpeg_quality: int = 78,
) -> bytes:
    """Encode an RGB or grayscale numpy array into compact PDF-ready image bytes.

    - For 1-bit monochrome output, writes a 1-bit PNG (embedded as bpc=1 Flate, ~30-50 KB/page).
    - For whitened grayscale output, quantizes to anti-aliased ``gray_levels`` tones and picks
      whichever of optimized PNG or grayscale JPEG is smaller.
    - For full-color scans (``prefer_lossless=False``), encodes compact optimized JPEG.
    """
    is_gray = image.ndim == 2 or (
        image.ndim >= 3
        and np.array_equal(image[:, :, 0], image[:, :, 1])
        and np.array_equal(image[:, :, 1], image[:, :, 2])
    )

    if is_gray:
        gray = image if image.ndim == 2 else image[:, :, 0]
        if monochrome_1bit:
            bw = Image.fromarray(np.where(gray > 180, 255, 0).astype(np.uint8), mode="L").convert(
                "1", dither=Image.Dither.NONE
            )
            buf = io.BytesIO()
            bw.save(buf, format="PNG", compress_level=3)
            return buf.getvalue()

        if prefer_lossless:
            q_gray = _quantize_gray(gray, gray_levels) if 2 < gray_levels < 256 else gray
            png_buf = io.BytesIO()
            png_image = Image.fromarray(q_gray, mode="L")
            png_image.save(png_buf, format="PNG", compress_level=3)
            png_bytes = png_buf.getvalue()

            # Compare against grayscale JPEG so photo-heavy pages stay compact too.
            jpg_buf = io.BytesIO()
            Image.fromarray(gray, mode="L").save(
                jpg_buf, format="JPEG", quality=jpeg_quality, optimize=True
            )
            jpg_bytes = jpg_buf.getvalue()
            # MuPDF recompresses PNG pixels on save. Only spend time optimizing
            # the temporary PNG if it could change the choice of image format.
            if len(png_bytes) > len(jpg_bytes):
                png_buf = io.BytesIO()
                png_image.save(png_buf, format="PNG", optimize=True)
                png_bytes = png_buf.getvalue()
            return png_bytes if len(png_bytes) <= len(jpg_bytes) else jpg_bytes

        jpg_buf = io.BytesIO()
        Image.fromarray(gray, mode="L").save(
            jpg_buf, format="JPEG", quality=jpeg_quality, optimize=True
        )
        return jpg_buf.getvalue()

    rgb = image[:, :, :3] if image.shape[2] == 4 else image
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    if prefer_lossless:
        pil_img.save(buf, format="PNG", optimize=True)
    else:
        pil_img.save(buf, format="JPEG", quality=jpeg_quality, optimize=True)
    return buf.getvalue()


@lru_cache(maxsize=4)
def _load_pymupdf_font(font_path_str: str | None) -> pymupdf.Font:
    if font_path_str:
        return pymupdf.Font(fontfile=font_path_str)
    return pymupdf.Font("china-s")


def _register_page_font(page: pymupdf.Page, font_path: Path | None) -> tuple[str, pymupdf.Font]:
    """Register CJK font on ``page`` and return ``(fontname, Font)`` for text measurement."""
    if font_path is not None:
        fontname = "pdfwork_cjk"
        font_str = str(font_path)
        page.insert_font(fontname=fontname, fontfile=font_str)
        return fontname, _load_pymupdf_font(font_str)
    return "china-s", _load_pymupdf_font(None)


def _draw_ocr_lines(
    page: pymupdf.Page,
    lines: Sequence[OcrLine],
    *,
    img_width: int,
    img_height: int,
    font_path: Path | None,
    render_mode: int,
    color: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    """Insert OCR text lines onto ``page`` using either invisible (3) or visible vector (0) mode."""
    if not lines or img_width <= 0 or img_height <= 0:
        return

    page_w = float(page.rect.width)
    page_h = float(page.rect.height)
    sx = page_w / float(img_width)
    sy = page_h / float(img_height)

    fontname, font_obj = _register_page_font(page, font_path)
    shape = page.new_shape()

    for ln in lines:
        text = ln.text.strip()
        if not text:
            continue

        rx0 = ln.box[0] * sx
        ry0 = ln.box[1] * sy
        rx1 = ln.box[2] * sx
        ry1 = ln.box[3] * sy
        box_w = max(1.0, rx1 - rx0)
        box_h = max(1.0, ry1 - ry0)

        fontsize = max(4.0, box_h * 0.86)
        measured_w = font_obj.text_length(text, fontsize=fontsize)
        baseline_y = ry0 + box_h * 0.82
        origin = pymupdf.Point(rx0, baseline_y)

        morph = None
        if render_mode == 3:
            # Invisible text layer: match OCR box width closely so cursor selection aligns accurately.
            if measured_w > 0.5:
                scale_x = box_w / measured_w
                if scale_x < 0.60 or scale_x > 1.75:
                    # Bring fontsize closer first, then apply gentle horizontal morph.
                    fontsize = max(4.0, min(box_h * 1.15, fontsize * scale_x))
                    measured_w = font_obj.text_length(text, fontsize=fontsize)
                    scale_x = box_w / measured_w if measured_w > 0.5 else 1.0
                scale_x = max(0.45, min(2.40, scale_x))
                if abs(scale_x - 1.0) > 0.03:
                    morph = (origin, pymupdf.Matrix(scale_x, 1.0))
        else:
            # Visible vector text: keep natural aspect ratio, shrink slightly only if it would overflow.
            if measured_w > box_w * 1.04 and measured_w > 0.5:
                fontsize = max(4.0, fontsize * (box_w / measured_w))

        shape.insert_text(
            origin,
            text,
            fontsize=fontsize,
            fontname=fontname,
            color=color,
            render_mode=render_mode,
            morph=morph,
        )

    shape.commit()


def _merge_boxes(
    boxes: list[tuple[int, int, int, int]],
    margin: int = 8,
) -> list[tuple[int, int, int, int]]:
    """Iteratively merge overlapping or nearly touching bounding boxes."""
    if len(boxes) <= 1:
        return boxes

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        out: list[tuple[int, int, int, int]] = []
        used = [False] * len(merged)
        for i, a in enumerate(merged):
            if used[i]:
                continue
            ax0, ay0, ax1, ay1 = a
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx0, by0, bx1, by1 = merged[j]
                if (
                    ax0 - margin <= bx1
                    and ax1 + margin >= bx0
                    and ay0 - margin <= by1
                    and ay1 + margin >= by0
                ):
                    ax0 = min(ax0, bx0)
                    ay0 = min(ay0, by0)
                    ax1 = max(ax1, bx1)
                    ay1 = max(ay1, by1)
                    used[j] = True
                    changed = True
            out.append((ax0, ay0, ax1, ay1))
        merged = out
    return merged


def extract_non_text_patches(
    whitened_image: np.ndarray,
    lines: Sequence[OcrLine],
    dpi: int = 220,
) -> list[tuple[tuple[int, int, int, int], np.ndarray]]:
    """Extract clean white-background image patches for figures, tables, and formulas.

    Masks out all recognized OCR text polygons from the whitened page, finds remaining
    significant dark ink regions (illustrations, plots, table borders, unrecognized equations),
    and returns ``[((x0, y0, x1, y1), patch_img), ...]`` with recognized text areas wiped clean
    inside each patch so vector text renders crisply on top.
    """
    if whitened_image.ndim == 2:
        gray = whitened_image
    else:
        gray = cv2.cvtColor(whitened_image, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape[:2]
    scale = dpi / 220.0

    # Foreground dark pixels on the whitened page.
    ink = (gray < 215).astype(np.uint8) * 255

    # Build a mask of all recognized OCR text regions (slightly padded to remove stroke fringes).
    text_mask = np.zeros((h, w), dtype=np.uint8)
    pad = max(2, int(round(3 * scale)))
    for ln in lines:
        if ln.polygon and len(ln.polygon) >= 3:
            pts = np.array(ln.polygon, dtype=np.int32)
            cv2.fillPoly(text_mask, [pts], 255)
        else:
            x0, y0, x1, y1 = [int(round(v)) for v in ln.box]
            cv2.rectangle(text_mask, (x0, y0), (x1, y1), 255, thickness=-1)

    if pad > 0:
        dil_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * pad + 1, 2 * pad + 1))
        text_mask = cv2.dilate(text_mask, dil_k)

    # Erase recognized text from ink mask.
    residual = cv2.bitwise_and(ink, cv2.bitwise_not(text_mask))

    # Suppress tiny 1-2px residual speckles left at text edges.
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    residual = cv2.morphologyEx(residual, cv2.MORPH_OPEN, open_k)

    # Dilate to group diagram strokes, axes, and formula symbols into cohesive patches.
    kw = max(9, int(round(16 * scale)) | 1)
    kh = max(7, int(round(12 * scale)) | 1)
    group_k = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    grouped = cv2.dilate(residual, group_k)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    min_dim = max(14, int(round(18 * scale)))
    min_box_area = max(300, int(round(480 * scale * scale)))
    min_ink_pixels = max(45, int(round(65 * scale * scale)))
    border_margin = max(4, int(round(8 * scale)))

    raw_boxes: list[tuple[int, int, int, int]] = []
    for label in range(1, num_labels):
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        bw = int(stats[label, cv2.CC_STAT_WIDTH])
        bh = int(stats[label, cv2.CC_STAT_HEIGHT])
        if (bw < min_dim and bh < min_dim) or (bw * bh) < min_box_area:
            continue

        # Ignore ultra-thin edge strips caused by scanner borders.
        if (x <= border_margin or x + bw >= w - border_margin) and bw < int(14 * scale):
            continue
        if (y <= border_margin or y + bh >= h - border_margin) and bh < int(14 * scale):
            continue

        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w, x + bw)
        y1 = min(h, y + bh)

        # Tighten to actual residual ink bounds inside this component.
        sub_res = residual[y0:y1, x0:x1]
        ys, xs = np.nonzero(sub_res)
        if len(xs) < min_ink_pixels:
            continue
        tx0 = max(0, x0 + int(xs.min()) - 4)
        ty0 = max(0, y0 + int(ys.min()) - 4)
        tx1 = min(w, x0 + int(xs.max()) + 5)
        ty1 = min(h, y0 + int(ys.max()) + 5)
        raw_boxes.append((tx0, ty0, tx1, ty1))

    merged_boxes = _merge_boxes(raw_boxes, margin=max(6, int(round(10 * scale))))

    # Prepare a white-wiped copy of the image so patches do not duplicate vector text.
    clean_canvas = whitened_image.copy()
    if clean_canvas.ndim == 2:
        clean_canvas[text_mask > 0] = 255
    else:
        clean_canvas[text_mask > 0] = (255, 255, 255)

    patches: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
    for bx0, by0, bx1, by1 in merged_boxes:
        crop = clean_canvas[by0:by1, bx0:bx1]
        if crop.size == 0:
            continue
        patches.append(((bx0, by0, bx1, by1), crop))
    return patches


def _downsample_for_embed(
    image: np.ndarray,
    *,
    render_dpi: int,
    source_dpi: float | None,
    min_embed_dpi: int = 150,
) -> np.ndarray:
    """Avoid bloating PDF size by not embedding pixels beyond the source scan's real DPI."""
    if source_dpi is None or source_dpi <= 0 or render_dpi <= min_embed_dpi:
        return image
    target_dpi = max(float(min_embed_dpi), min(float(render_dpi), float(source_dpi)))
    if target_dpi >= render_dpi * 0.94:
        return image
    scale = target_dpi / float(render_dpi)
    h, w = image.shape[:2]
    new_w = max(16, int(round(w * scale)))
    new_h = max(16, int(round(h * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def build_layered_page(
    out_doc: pymupdf.Document,
    page_rect: pymupdf.Rect,
    processed_image: np.ndarray,
    lines: Sequence[OcrLine],
    *,
    font_path: Path | None,
    prefer_lossless: bool = True,
    render_dpi: int = 220,
    source_dpi: float | None = None,
    monochrome_1bit: bool = False,
    gray_levels: int = 8,
) -> pymupdf.Page:
    """Create a page with the whitened scan image + aligned invisible CJK text layer."""
    out_page = out_doc.new_page(width=page_rect.width, height=page_rect.height)
    embed_image = _downsample_for_embed(
        processed_image,
        render_dpi=render_dpi,
        source_dpi=source_dpi,
    )
    img_bytes = _encode_image_bytes(
        embed_image,
        prefer_lossless=prefer_lossless,
        monochrome_1bit=monochrome_1bit,
        gray_levels=gray_levels,
    )
    out_page.insert_image(out_page.rect, stream=img_bytes)

    img_h, img_w = processed_image.shape[:2]
    _draw_ocr_lines(
        out_page,
        lines,
        img_width=img_w,
        img_height=img_h,
        font_path=font_path,
        render_mode=3,
    )
    return out_page


def build_vector_page(
    out_doc: pymupdf.Document,
    page_rect: pymupdf.Rect,
    processed_image: np.ndarray,
    lines: Sequence[OcrLine],
    *,
    font_path: Path | None,
    keep_non_text_patches: bool = True,
    dpi: int = 220,
) -> tuple[pymupdf.Page, int]:
    """Create a pure-white vector page with black native text and optional figure/formula patches."""
    out_page = out_doc.new_page(width=page_rect.width, height=page_rect.height)
    img_h, img_w = processed_image.shape[:2]
    sx = float(page_rect.width) / float(img_w)
    sy = float(page_rect.height) / float(img_h)

    patch_count = 0
    if keep_non_text_patches:
        patches = extract_non_text_patches(processed_image, lines, dpi=dpi)
        for (bx0, by0, bx1, by1), crop in patches:
            rect = pymupdf.Rect(bx0 * sx, by0 * sy, bx1 * sx, by1 * sy)
            if rect.width < 1.0 or rect.height < 1.0:
                continue
            patch_bytes = _encode_image_bytes(crop, prefer_lossless=True)
            out_page.insert_image(rect, stream=patch_bytes)
            patch_count += 1

    _draw_ocr_lines(
        out_page,
        lines,
        img_width=img_w,
        img_height=img_h,
        font_path=font_path,
        render_mode=0,
        color=(0.0, 0.0, 0.0),
    )
    return out_page, patch_count


def save_optimized_pdf(doc: pymupdf.Document, output_path: Path) -> None:
    """Subset embedded fonts and save the PDF with deflate compression."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc.subset_fonts()
    except Exception:
        # Font subsetting is a size optimization; never fail saving if an edge font rejects it.
        pass
    doc.save(
        str(output_path),
        garbage=4,
        deflate=True,
        clean=True,
    )
