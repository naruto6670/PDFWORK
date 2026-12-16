"""Batch discovery and end-to-end PDF conversion pipeline."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np
import pymupdf

from pdfwork.config import ConvertOptions, FileResult, PageOutcome, format_page_timing
from pdfwork.ocr_engine import OcrLine, lines_to_text
from pdfwork.ocr_page import recognize_page
from pdfwork.pdf_builder import (
    build_layered_page,
    build_vector_page,
    resolve_cjk_font_path,
    save_optimized_pdf,
)
from pdfwork.pdf_inspector import (
    SourceRasterInfo,
    extract_clean_text,
    inspect_page_raster_info,
    is_native_text_page,
)
from pdfwork.preprocess import preprocess_page_image
from pdfwork.text_exporter import export_document_text

ProgressCallback = Callable[[str, int, int, str], None]


def is_generated_output_pdf(path: Path) -> bool:
    """Return True if ``path`` looks like an already-generated ``*_native.pdf`` output."""
    return path.suffix.lower() == ".pdf" and path.stem.lower().endswith("_native")


def discover_pdf_files(
    inputs: Sequence[Path | str],
    *,
    recursive: bool = False,
    skip_generated: bool = True,
) -> list[Path]:
    """Expand files and directories into a deduplicated ordered list of PDF paths."""
    found: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        resolved = p.resolve()
        if resolved in seen:
            return
        if not resolved.is_file() or resolved.suffix.lower() != ".pdf":
            return
        if skip_generated and is_generated_output_pdf(resolved):
            return
        seen.add(resolved)
        found.append(resolved)

    for raw in inputs:
        p = Path(raw)
        if p.is_file():
            # Explicit file input: accept unless it is not a PDF.
            if p.suffix.lower() == ".pdf":
                resolved = p.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(resolved)
        elif p.is_dir():
            iterator: Iterable[Path] = p.rglob("*.pdf") if recursive else p.glob("*.pdf")
            for item in sorted(iterator):
                _add(item)

    return found


def compute_output_pdf_path(input_pdf: Path, output_dir: Path | None = None) -> Path:
    """Compute the destination ``*_native.pdf`` path without overwriting the source file."""
    target_dir = output_dir.resolve() if output_dir is not None else input_pdf.parent
    stem = input_pdf.stem
    if stem.lower().endswith("_native"):
        out_name = f"{stem}_out.pdf"
    else:
        out_name = f"{stem}_native.pdf"
    return target_dir / out_name


def _render_page_to_rgb(page: pymupdf.Page, dpi: int) -> np.ndarray:
    pix = page.get_pixmap(dpi=dpi, alpha=False)
    arr = np.frombuffer(pix.samples_mv, dtype=np.uint8)
    return arr.reshape(pix.height, pix.width, pix.n).copy()


@dataclass
class _Scan:
    image: np.ndarray
    angle: float
    raster: SourceRasterInfo
    ocr: Future[tuple[list[OcrLine], str]]


def _prepare_page(
    page: pymupdf.Page, opts: ConvertOptions, worker: ThreadPoolExecutor,
) -> _Scan | None:
    if opts.skip_native and not opts.force and is_native_text_page(page, min_chars=opts.native_min_chars):
        return None
    raster = inspect_page_raster_info(page)
    image = _render_page_to_rgb(page, opts.dpi)
    if opts.whiten_mode != "off":
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    processed, angle = preprocess_page_image(image, whiten_mode=opts.whiten_mode, deskew=opts.deskew)
    return _Scan(processed, angle, raster, worker.submit(recognize_page, processed, opts))


def _can_prefetch(rect: pymupdf.Rect, dpi: int) -> bool:
    # Avoid holding two high-resolution pages and float preprocessing buffers together.
    return rect.width * rect.height * (dpi / 72) ** 2 <= 10_000_000


def convert_pdf_file(
    input_pdf: Path | str,
    options: ConvertOptions | None = None,
    *,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> FileResult:
    """Convert a single scanned/mixed PDF file to a clean native PDF."""
    opts = options or ConvertOptions()
    src_path = Path(input_pdf).resolve()
    result = FileResult(input_path=src_path)
    t0 = time.perf_counter()

    if not src_path.is_file():
        result.error = f"文件不存在: {src_path}"
        return result

    out_pdf_path = compute_output_pdf_path(src_path, opts.output_dir)
    font_path = resolve_cjk_font_path()

    src_doc: pymupdf.Document | None = None
    out_doc: pymupdf.Document | None = None
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pdfwork-ocr")

    try:
        src_doc = pymupdf.open(str(src_path))
        out_doc = pymupdf.open()
        total_pages = len(src_doc)
        result.total_pages = total_pages

        if progress_callback:
            progress_callback(src_path.name, 0, total_pages, f"开始处理 {src_path.name} ({total_pages} 页)")

        prepared: _Scan | None = None
        prepared_index = -1
        for idx in range(total_pages):
            if cancel_event is not None and cancel_event.is_set():
                result.cancelled = True
                if progress_callback:
                    progress_callback(src_path.name, idx, total_pages, "已取消转换")
                return result

            src_page = src_doc[idx]
            # Only numpy arrays enter the worker. All MuPDF calls stay on this thread.
            scan = prepared if prepared_index == idx else _prepare_page(src_page, opts, worker)
            prepared = None

            if scan is None:
                out_doc.insert_pdf(src_doc, from_page=idx, to_page=idx)
                page_text = extract_clean_text(src_page)
                result.native_pages += 1
                result.pages.append(
                    PageOutcome(page_index=idx, source="native", text=page_text)
                )
                status = f"第 {idx + 1}/{total_pages} 页：保留已有原生文字"
            else:
                if (
                    opts.performance != "eco" and idx + 1 < total_pages
                    and _can_prefetch(src_page.rect, opts.dpi)
                    and _can_prefetch(src_doc[idx + 1].rect, opts.dpi)
                    and not (cancel_event and cancel_event.is_set())
                ):
                    prepared_index = idx + 1
                    prepared = _prepare_page(src_doc[prepared_index], opts, worker)
                lines, backend = scan.ocr.result()
                if cancel_event and cancel_event.is_set():
                    result.cancelled = True
                    return result
                processed, skew_angle, raster_info = scan.image, scan.angle, scan.raster
                page_text = lines_to_text(lines)

                patch_count = 0
                if opts.mode == "vector":
                    _, patch_count = build_vector_page(
                        out_doc,
                        src_page.rect,
                        processed,
                        lines,
                        font_path=font_path,
                        keep_non_text_patches=opts.keep_non_text_patches,
                        dpi=opts.dpi,
                    )
                else:
                    use_1bit = opts.whiten_mode != "off" and (
                        opts.compact or raster_info.is_monochrome_1bit
                    )
                    gray_levels = 4 if opts.whiten_mode == "strong" else 8
                    build_layered_page(
                        out_doc,
                        src_page.rect,
                        processed,
                        lines,
                        font_path=font_path,
                        prefer_lossless=(opts.whiten_mode != "off"),
                        render_dpi=opts.dpi,
                        source_dpi=raster_info.effective_dpi,
                        monochrome_1bit=use_1bit,
                        gray_levels=gray_levels,
                    )

                result.ocr_pages += 1
                result.pages.append(
                    PageOutcome(
                        page_index=idx,
                        source="ocr",
                        text=page_text,
                        line_count=len(lines),
                        skew_angle=skew_angle,
                        patch_count=patch_count,
                        backend=backend,
                    )
                )
                extra = f"，纠偏 {skew_angle:+.1f}°" if abs(skew_angle) >= 0.4 else ""
                if opts.mode == "vector" and patch_count > 0:
                    extra += f"，保留 {patch_count} 处图/公式贴片"
                status = f"第 {idx + 1}/{total_pages} 页：{backend}，{len(lines)} 行{extra}"
                del processed, scan

            if progress_callback:
                timing = format_page_timing(time.perf_counter() - t0, idx + 1, total_pages)
                progress_callback(src_path.name, idx + 1, total_pages, f"{status}，{timing}")

        if cancel_event and cancel_event.is_set():
            result.cancelled = True
            return result
        save_optimized_pdf(out_doc, out_pdf_path)
        result.output_pdf = out_pdf_path

        if opts.export_text != "none":
            result.exported_text_path = export_document_text(
                out_pdf_path,
                src_path.name,
                result.pages,
                opts.export_text,
            )

    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    finally:
        worker.shutdown(wait=True, cancel_futures=True)
        if out_doc is not None:
            out_doc.close()
        if src_doc is not None:
            src_doc.close()
        result.elapsed_seconds = time.perf_counter() - t0

    return result


def convert_batch(
    inputs: Sequence[Path | str],
    options: ConvertOptions | None = None,
    *,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> list[FileResult]:
    """Convert multiple PDF files or folders, isolating single-file errors."""
    opts = options or ConvertOptions()
    pdf_files = discover_pdf_files(inputs, recursive=opts.recursive, skip_generated=True)
    results: list[FileResult] = []

    for pdf_path in pdf_files:
        if cancel_event is not None and cancel_event.is_set():
            break
        res = convert_pdf_file(
            pdf_path,
            opts,
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        results.append(res)
        if res.cancelled:
            break

    return results
