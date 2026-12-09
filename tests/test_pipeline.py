"""End-to-end integration tests for PDFWork pipeline (layered, vector, mixed PDF, export)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from pdfwork.config import ConvertOptions
from pdfwork.pdf_builder import resolve_cjk_font_path
from pdfwork.pipeline import convert_pdf_file, discover_pdf_files


def _load_pil_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = resolve_cjk_font_path()
    if font_path is not None:
        return ImageFont.truetype(str(font_path), size=size)
    return ImageFont.load_default()


def _render_synthetic_scan_png(
    lines: list[str],
    *,
    width: int = 1240,
    height: int = 1754,
    with_diagram: bool = False,
) -> bytes:
    """Create a realistic gray-shadowed scanned document page image as PNG bytes."""
    xs = np.linspace(165.0, 215.0, width, dtype=np.float32)
    ys = np.linspace(-12.0, 12.0, height, dtype=np.float32)[:, None]
    bg = np.clip(xs[None, :] + ys, 145, 225).astype(np.uint8)
    rgb = np.stack([bg, bg, bg], axis=-1)

    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    font = _load_pil_font(44)

    y = 160
    for text in lines:
        draw.text((120, y), text, fill=(25, 25, 25), font=font)
        y += 96

    if with_diagram:
        # Draw a crisp geometric diagram below the text to test non-text patch extraction.
        draw.rectangle((180, 760, 620, 1120), outline=(20, 20, 20), width=6)
        draw.ellipse((260, 820, 540, 1060), outline=(20, 20, 20), width=6)
        draw.line((180, 940, 620, 940), fill=(20, 20, 20), width=5)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _create_scanned_pdf(path: Path, lines: list[str], *, with_diagram: bool = False) -> None:
    png_bytes = _render_synthetic_scan_png(lines, with_diagram=with_diagram)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(page.rect, stream=png_bytes)
    doc.save(str(path))
    doc.close()


def _create_mixed_pdf(path: Path) -> None:
    font_path = resolve_cjk_font_path()
    doc = pymupdf.open()

    # Page 1: Pure native vector text page (> 20 chars, zero images)
    p1 = doc.new_page(width=595, height=842)
    if font_path is not None:
        p1.insert_font(fontname="cjk", fontfile=str(font_path))
        fname = "cjk"
    else:
        fname = "china-s"
    p1.insert_text(
        pymupdf.Point(72, 120),
        "这是第一页原生矢量文字内容，系统应当智能保留该页面而不重新扫描。",
        fontsize=14,
        fontname=fname,
        color=(0, 0, 0),
    )

    # Page 2: Pure scanned raster image page (zero native text)
    p2 = doc.new_page(width=595, height=842)
    png_bytes = _render_synthetic_scan_png(
        [
            "第二页扫描件识别验证",
            "Scanned Page OCR Test 2026",
        ]
    )
    p2.insert_image(p2.rect, stream=png_bytes)

    doc.save(str(path))
    doc.close()


def test_layered_mode_and_markdown_export(tmp_path: Path) -> None:
    src_pdf = tmp_path / "scanned.pdf"
    _create_scanned_pdf(
        src_pdf,
        [
            "轻量级扫描文档转换测试",
            "Hello Native PDF 2026",
            "白底黑字与隐藏文字层验证",
        ],
    )
    orig_bytes = src_pdf.read_bytes()

    opts = ConvertOptions(mode="layered", dpi=200, whiten_mode="auto", export_text="md")
    res = convert_pdf_file(src_pdf, opts)

    assert res.ok, f"Conversion failed: {res.error}"
    assert res.output_pdf == tmp_path / "scanned_native.pdf"
    assert res.output_pdf.is_file()
    assert src_pdf.read_bytes() == orig_bytes  # Original untouched
    assert res.ocr_pages == 1
    assert res.native_pages == 0

    # Check exported Markdown file
    assert res.exported_text_path == tmp_path / "scanned_native.md"
    md_text = res.exported_text_path.read_text(encoding="utf-8")
    assert "Hello" in md_text or "2026" in md_text
    assert "扫描" in md_text or "白底黑字" in md_text

    # Check generated PDF readability and whitened visual background
    with pymupdf.open(str(res.output_pdf)) as out_doc:
        assert len(out_doc) == 1
        page = out_doc[0]
        extracted = page.get_text("text")
        assert "2026" in extracted
        assert ("扫描" in extracted) or ("测试" in extracted) or ("白底" in extracted)
        assert len(page.get_images()) >= 1

        # Render output page and confirm white background
        pix = page.get_pixmap(dpi=100, alpha=False)
        arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
        assert float(np.median(arr)) >= 248.0


def test_vector_mode_preserves_diagram_patch_without_fullpage_bg(tmp_path: Path) -> None:
    src_pdf = tmp_path / "diagram_scan.pdf"
    out_dir = tmp_path / "vec_out"
    _create_scanned_pdf(
        src_pdf,
        [
            "矢量重建模式测试",
            "Vector Mode Verification 12345",
        ],
        with_diagram=True,
    )

    opts = ConvertOptions(
        mode="vector",
        dpi=200,
        whiten_mode="auto",
        keep_non_text_patches=True,
        output_dir=out_dir,
    )
    res = convert_pdf_file(src_pdf, opts)

    assert res.ok, f"Vector conversion failed: {res.error}"
    assert res.output_pdf == out_dir / "diagram_scan_native.pdf"
    assert res.pages[0].patch_count >= 1

    with pymupdf.open(str(res.output_pdf)) as out_doc:
        page = out_doc[0]
        extracted = page.get_text("text")
        assert "12345" in extracted or "Vector" in extracted
        assert ("矢量" in extracted) or ("重建" in extracted) or ("测试" in extracted)

        # Ensure there is NO full-page scanned background image
        page_area = float(page.rect.width * page.rect.height)
        for info in page.get_image_info(xrefs=False):
            rect = pymupdf.Rect(info["bbox"]) & page.rect
            coverage = float(rect.width * rect.height) / page_area
            assert coverage < 0.50, f"Unexpected full-page image in vector mode: coverage={coverage}"


def test_mixed_pdf_smart_passthrough_and_skip_generated(tmp_path: Path) -> None:
    mixed_pdf = tmp_path / "mixed.pdf"
    _create_mixed_pdf(mixed_pdf)

    res = convert_pdf_file(mixed_pdf, ConvertOptions(mode="layered", dpi=200))
    assert res.ok, f"Mixed PDF conversion failed: {res.error}"
    assert res.total_pages == 2
    assert res.native_pages == 1
    assert res.ocr_pages == 1
    assert res.pages[0].source == "native"
    assert res.pages[1].source == "ocr"

    with pymupdf.open(str(res.output_pdf)) as out_doc:
        # Page 1 remained native without rasterization
        p1 = out_doc[0]
        assert "智能保留" in p1.get_text("text")
        assert len(p1.get_images()) == 0

        # Page 2 now has OCR text layer
        p2 = out_doc[1]
        p2_text = p2.get_text("text")
        assert "2026" in p2_text or "OCR" in p2_text
        assert ("扫描" in p2_text) or ("验证" in p2_text)

    # Batch discovery in tmp_path should only see mixed.pdf, skipping mixed_native.pdf
    discovered = discover_pdf_files([tmp_path], recursive=False, skip_generated=True)
    assert discovered == [mixed_pdf.resolve()]


def test_compact_mode_uses_1bit_and_reduces_size(tmp_path: Path) -> None:
    src_pdf = tmp_path / "dense_scan.pdf"
    _create_scanned_pdf(
        src_pdf,
        [
            "高压缩小体积模式测试",
            "Compact 1-Bit PDF Compression 2026",
            "白底黑字压缩后体积显著下降",
        ],
    )
    res_std = convert_pdf_file(
        src_pdf,
        ConvertOptions(mode="layered", dpi=200, compact=False, output_dir=tmp_path / "std"),
    )
    res_cmp = convert_pdf_file(
        src_pdf,
        ConvertOptions(mode="layered", dpi=200, compact=True, output_dir=tmp_path / "cmp"),
    )
    assert res_std.ok and res_cmp.ok
    assert res_cmp.output_pdf.stat().st_size < res_std.output_pdf.stat().st_size

    with pymupdf.open(str(res_cmp.output_pdf)) as doc:
        info = doc[0].get_image_info(xrefs=False)[0]
        assert info["bpc"] == 1
        assert "2026" in doc[0].get_text("text")
