from functools import lru_cache
from threading import Event, get_ident
from types import SimpleNamespace

import numpy as np
import onnxruntime
import pymupdf
import pytest

from pdfwork import ocr_engine, ocr_page, pipeline
from pdfwork.config import ConvertOptions
from pdfwork.ocr_engine import OcrLine


@pytest.mark.parametrize("silent", [True, False])
def test_failed_cuda_retries_same_page_and_stays_on_cpu(monkeypatch, silent):
    calls = []

    @lru_cache
    def make_engine(cuda, threads):
        def run(image):
            calls.append((cuda, threads))
            if cuda and not silent:
                raise RuntimeError("out of GPU memory")
            return "gpu" if cuda else "cpu"

        run.text_det = SimpleNamespace(session=SimpleNamespace(
            session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])
        ))
        return run

    monkeypatch.setattr(ocr_engine, "_CUDA_FAILED", False)
    monkeypatch.setattr(ocr_engine, "_make_engine", make_engine)
    monkeypatch.setattr(ocr_engine.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(onnxruntime, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    for mode in ("auto", "auto", "eco", "cpu"):
        value, label = ocr_engine._infer(np.zeros((5, 5, 3)), mode, 3 if mode == "cpu" else None)
        assert "CPU" in label and value == "cpu"
    assert calls == [(True, 8), (False, 8), (False, 8), (False, 2), (False, 3)]


def test_ocr_dpi_cache_and_box_alignment(monkeypatch, tmp_path):
    sizes = []

    def recognize(image, **kwargs):
        h, w = image.shape[:2]
        sizes.append((h, w))
        return [OcrLine((0, 0, w, h), "文字", 0.99, ((w, h),))], "cpu"

    monkeypatch.setattr(ocr_page, "recognize_with_backend", recognize)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    image = np.full((199, 301, 3), 255, np.uint8)
    opts = ConvertOptions(ocr_dpi=110, cache_ocr=True)
    lines, _ = ocr_page.recognize_page(image, opts)
    assert sizes == [(100, 150)]
    assert lines[0].box == pytest.approx((0, 0, 301, 199))
    assert lines[0].polygon[0] == pytest.approx((301, 199))
    assert ocr_page.recognize_page(image, opts) == (lines, "OCR 缓存")
    ocr_page._cache_path(image, opts).write_text("broken")
    ocr_page.recognize_page(image, opts)
    image[0, 0, :] = 0
    ocr_page.recognize_page(image, opts)
    opts.ocr_dpi = 300
    ocr_page.recognize_page(image, opts)
    assert sizes == [(100, 150)] * 3 + [(199, 301)]


def test_pipelined_order_and_cancellation(tmp_path, monkeypatch):
    src = tmp_path / "input.pdf"
    with pymupdf.open() as doc:
        for width in (150, 160, 170, 180):
            page = doc.new_page(width=width, height=200)
            if width == 170:
                page.insert_text((10, 50), "Text page preserved as native", fontsize=8)
        doc.save(src)

    owner = get_ident()
    worker_ids = set()

    def recognize(image, opts):
        worker_ids.add(get_ident())
        return [OcrLine((10, 10, 60, 30), str(image.shape[1]), 1.0)], "test"

    monkeypatch.setattr(pipeline, "recognize_page", recognize)
    opts = ConvertOptions(dpi=72, whiten_mode="off", deskew=False)
    result = pipeline.convert_pdf_file(src, opts)
    assert result.ok, result.error
    assert len(worker_ids) == 1 and owner not in worker_ids
    assert [page.text for page in result.pages] == ["150", "160", "Text page preserved as native", "180"]
    with pymupdf.open(result.output_pdf) as output:
        assert [page.rect.width for page in output] == [150, 160, 170, 180]

    cancel = Event()
    opts.output_dir = tmp_path / "cancel"
    result = pipeline.convert_pdf_file(
        src, opts, cancel_event=cancel,
        progress_callback=lambda _, done, *args: cancel.set() if done == 1 else None,
    )
    assert result.cancelled and not result.error
    assert not (opts.output_dir / "input_native.pdf").exists()
