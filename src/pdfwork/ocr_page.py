"""Recognize a page at an optional lower DPI and keep boxes in render coordinates."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from pdfwork.config import ConvertOptions
from pdfwork.ocr_engine import OcrLine, recognize_with_backend


def _cache_path(image: np.ndarray, opts: ConvertOptions) -> Path:
    root = Path(os.getenv("LOCALAPPDATA") or os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    key = ("v1", version("rapidocr"), image.shape, opts.dpi, opts.ocr_dpi, opts.performance)
    digest = hashlib.sha256(repr(key).encode())
    digest.update(np.ascontiguousarray(image))
    return root / "PDFWork" / "ocr" / (digest.hexdigest() + ".json")


def _read_cache(path: Path) -> list[OcrLine] | None:
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
        lines = []
        for item in records:
            x0, y0, x1, y1 = map(float, item["box"])
            polygon = tuple((float(x), float(y)) for x, y in item["polygon"])
            lines.append(OcrLine((x0, y0, x1, y1), str(item["text"]), float(item["score"]), polygon))
        return lines or None
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _write_cache(path: Path, lines: list[OcrLine]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as staging:
            tmp = Path(staging) / "page.json"
            tmp.write_text(json.dumps([asdict(line) for line in lines], ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, path)
    except OSError as exc:
        logging.getLogger(__name__).warning("无法保存 OCR 缓存 (%s)", exc)


def recognize_page(image: np.ndarray, opts: ConvertOptions) -> tuple[list[OcrLine], str]:
    path = _cache_path(image, opts) if opts.cache_ocr else None
    if path is not None and (cached := _read_cache(path)) is not None:
        return cached, "OCR 缓存"

    h, w = image.shape[:2]
    sample = image
    if opts.ocr_dpi and opts.ocr_dpi < opts.dpi:
        ratio = opts.ocr_dpi / opts.dpi
        size = (max(1, round(w * ratio)), max(1, round(h * ratio)))
        sample = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    lines, backend = recognize_with_backend(
        sample, performance=opts.performance, threads=opts.ocr_threads,
    )
    if sample is not image:
        sx, sy = w / sample.shape[1], h / sample.shape[0]
        for line in lines:
            x0, y0, x1, y1 = line.box
            line.box = (x0 * sx, y0 * sy, x1 * sx, y1 * sy)
            line.polygon = tuple((x * sx, y * sy) for x, y in line.polygon)
    if path is not None and lines:
        _write_cache(path, lines)
    return lines, backend
