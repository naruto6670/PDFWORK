"""RapidOCR with bounded CPU parallelism, optional CUDA and multi-column reading order."""

from __future__ import annotations

import logging
import os
import re
import statistics
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import cv2
import numpy as np

from pdfwork.config import Performance

_ENGINE_LOCK = threading.Lock()
_CUDA_FAILED = False
_CUDA = "CUDAExecutionProvider"

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


@dataclass(slots=True)
class OcrLine:
    """Single recognized text line in image pixel coordinates."""

    box: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    text: str
    score: float
    polygon: tuple[tuple[float, float], ...] = ()

    @property
    def width(self) -> float:
        return max(0.0, self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return max(0.0, self.box[3] - self.box[1])

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])


@lru_cache(maxsize=1)
def _make_engine(cuda: bool, threads: int) -> Any:
    from rapidocr import RapidOCR

    params: dict[str, Any] = {"EngineConfig.onnxruntime.intra_op_num_threads": threads}
    if cuda:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
        params.update({
            "EngineConfig.onnxruntime.use_cuda": True,
            # Retain FP32 precision for dense small characters.
            "EngineConfig.onnxruntime.cuda_ep_cfg.use_tf32": 0,
            # Scans have variable line widths. Avoid exhaustive tuning for each shape.
            "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
        })
    return RapidOCR(params=params)


def get_ocr_engine() -> Any:
    """Return the raw CPU engine for callers of the original public API."""
    with _ENGINE_LOCK:
        return _make_engine(False, min(os.cpu_count() or 1, 8))


def _cuda_active(engine: Any) -> bool:
    # RapidOCR lazily creates the classifier/recognizer after a non-empty detection.
    models = [getattr(engine, key, None) for key in ("text_det", "text_cls", "text_rec")]
    return models[0] is not None and all(
        model.session.session.get_providers()[:1] == [_CUDA]
        for model in models if model is not None
    )


def _infer(bgr: np.ndarray, performance: Performance, threads: int | None) -> tuple[Any, str]:
    import onnxruntime as ort

    global _CUDA_FAILED
    count = min(os.cpu_count() or 1, threads or (2 if performance == "eco" else 8))
    # RapidOCR mutates detection/recognition settings during calls, including web requests.
    with _ENGINE_LOCK:
        if performance == "auto" and not _CUDA_FAILED and _CUDA in ort.get_available_providers():
            try:
                engine = _make_engine(True, count)
                output = engine(bgr)
                if _cuda_active(engine):
                    return output, "GPU · CUDA"
                raise RuntimeError("CUDA provider unavailable in OCR session")
            except Exception as exc:
                _CUDA_FAILED = True
                _make_engine.cache_clear()
                logging.getLogger(__name__).warning("CUDA 不可用，改用 CPU 重试本页 (%s)", exc)
        fallback = performance == "auto" and _CUDA_FAILED
        label = "回退 CPU" if fallback else "CPU"
        return _make_engine(False, count)(bgr), f"{label} · {count} 线程"


def _poly_to_bbox(poly: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _parse_rapidocr_result(result: Any) -> list[OcrLine]:
    """Normalize outputs across RapidOCR 2.x/3.x and legacy tuple formats."""
    lines: list[OcrLine] = []
    if result is None:
        return lines

    # RapidOCR v2/v3 returns a RapidOCROutput object with .boxes, .txts, .scores
    if hasattr(result, "boxes") and hasattr(result, "txts"):
        boxes = result.boxes
        txts = result.txts
        scores = getattr(result, "scores", None)
        if boxes is None or txts is None:
            return lines
        for idx, (raw_box, raw_txt) in enumerate(zip(boxes, txts)):
            text = str(raw_txt).strip()
            if not text:
                continue
            poly = tuple((float(p[0]), float(p[1])) for p in raw_box)
            bbox = _poly_to_bbox(poly)
            score = float(scores[idx]) if scores is not None and idx < len(scores) else 1.0
            lines.append(OcrLine(box=bbox, text=text, score=score, polygon=poly))
        return lines

    # Legacy rapidocr_onnxruntime format: (list_of_[box, text, score], elapse)
    items = result[0] if isinstance(result, tuple) and len(result) > 0 else result
    if not items:
        return lines
    for item in items:
        if not item or len(item) < 2:
            continue
        raw_box, raw_txt = item[0], item[1]
        score = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
        text = str(raw_txt).strip()
        if not text:
            continue
        poly = tuple((float(p[0]), float(p[1])) for p in raw_box)
        bbox = _poly_to_bbox(poly)
        lines.append(OcrLine(box=bbox, text=text, score=score, polygon=poly))
    return lines


def recognize_image(
    image: np.ndarray,
    *,
    min_score: float = 0.30,
    sort_order: bool = True,
) -> list[OcrLine]:
    """Run RapidOCR on an RGB or grayscale numpy image and return recognized lines."""
    return recognize_with_backend(image, min_score=min_score, sort_order=sort_order)[0]


def recognize_with_backend(
    image: np.ndarray,
    *,
    performance: Performance = "auto",
    threads: int | None = None,
    min_score: float = 0.30,
    sort_order: bool = True,
) -> tuple[list[OcrLine], str]:
    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
    else:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    result, backend = _infer(bgr, performance, threads)
    raw_lines = _parse_rapidocr_result(result)
    filtered = [ln for ln in raw_lines if ln.score >= min_score and ln.text.strip()]

    if sort_order and filtered:
        page_w = float(image.shape[1])
        filtered = sort_reading_order(filtered, page_width=page_w)
    return filtered, backend


def _sort_single_column(lines: Sequence[OcrLine]) -> list[OcrLine]:
    """Cluster lines into visual rows and sort top-to-bottom, left-to-right."""
    if len(lines) <= 1:
        return list(lines)

    ordered_by_y = sorted(lines, key=lambda ln: (ln.cy, ln.box[0]))
    rows: list[list[OcrLine]] = []
    row_centers: list[float] = []
    row_heights: list[float] = []

    for ln in ordered_by_y:
        placed = False
        for idx in range(len(rows) - 1, -1, -1):
            tol = max(4.0, 0.52 * min(row_heights[idx], max(ln.height, 4.0)))
            if abs(ln.cy - row_centers[idx]) <= tol:
                rows[idx].append(ln)
                # Update running mean center/height
                row_centers[idx] = sum(item.cy for item in rows[idx]) / len(rows[idx])
                row_heights[idx] = sum(item.height for item in rows[idx]) / len(rows[idx])
                placed = True
                break
            if ln.cy - row_centers[idx] > max(row_heights[idx], ln.height) * 1.5:
                break
        if not placed:
            rows.append([ln])
            row_centers.append(ln.cy)
            row_heights.append(max(ln.height, 4.0))

    result: list[OcrLine] = []
    for row in rows:
        row.sort(key=lambda item: item.box[0])
        result.extend(row)
    return result


def _detect_two_column_gutter(lines: Sequence[OcrLine], page_width: float) -> float | None:
    """Detect a clear vertical gutter X coordinate for two-column layouts, or None."""
    if len(lines) < 6 or page_width <= 0:
        return None

    tol = page_width * 0.015
    best_gutter: float | None = None
    best_metric = -1e9

    # Search middle 36% .. 64% of the page width for a clean vertical separation band.
    for pct in range(36, 65):
        gx = page_width * (pct / 100.0)
        left_lines = [ln for ln in lines if ln.box[2] <= gx + tol]
        right_lines = [ln for ln in lines if ln.box[0] >= gx - tol]
        cross_lines = [ln for ln in lines if ln.box[2] > gx + tol and ln.box[0] < gx - tol]

        if len(left_lines) < 3 or len(right_lines) < 3:
            continue

        # Too many lines crossing the candidate gutter => probably single column.
        if len(cross_lines) > 0.35 * (len(left_lines) + len(right_lines)):
            continue

        # Left and right columns must overlap substantially in vertical span.
        ly0 = min(ln.box[1] for ln in left_lines)
        ly1 = max(ln.box[3] for ln in left_lines)
        ry0 = min(ln.box[1] for ln in right_lines)
        ry1 = max(ln.box[3] for ln in right_lines)
        overlap = max(0.0, min(ly1, ry1) - max(ly0, ry0))
        min_col_h = max(1.0, min(ly1 - ly0, ry1 - ry0))
        if overlap / min_col_h < 0.30:
            continue

        # Prefer high balanced column counts, low crossings, and proximity to center.
        center_penalty = abs(pct - 50) * 0.05
        metric = min(len(left_lines), len(right_lines)) - 2.0 * len(cross_lines) - center_penalty
        if metric > best_metric:
            best_metric = metric
            best_gutter = gx

    return best_gutter


def sort_reading_order(lines: Sequence[OcrLine], page_width: float) -> list[OcrLine]:
    """Order OCR lines naturally, handling single-column and two-column layouts.

    In two-column pages, full-width spanning lines (titles, headers, captions, footers)
    act as vertical section dividers: within each band between spanning elements,
    left-column lines are read top-to-bottom followed by right-column lines top-to-bottom.
    """
    if len(lines) <= 1:
        return list(lines)

    gutter = _detect_two_column_gutter(lines, page_width)
    if gutter is None:
        return _sort_single_column(lines)

    tol = page_width * 0.015
    spanning: list[OcrLine] = []
    column_lines: list[OcrLine] = []
    for ln in lines:
        if ln.box[0] < gutter - tol and ln.box[2] > gutter + tol:
            spanning.append(ln)
        else:
            column_lines.append(ln)

    spanning = _sort_single_column(spanning)

    # Partition column lines into vertical bands separated by spanning elements.
    result: list[OcrLine] = []
    prev_y = -1e9
    for span_ln in spanning:
        band = [ln for ln in column_lines if prev_y <= ln.cy < span_ln.cy]
        left = [ln for ln in band if ln.cx < gutter]
        right = [ln for ln in band if ln.cx >= gutter]
        result.extend(_sort_single_column(left))
        result.extend(_sort_single_column(right))
        result.append(span_ln)
        prev_y = span_ln.cy

    tail_band = [ln for ln in column_lines if ln.cy >= prev_y]
    left_tail = [ln for ln in tail_band if ln.cx < gutter]
    right_tail = [ln for ln in tail_band if ln.cx >= gutter]
    result.extend(_sort_single_column(left_tail))
    result.extend(_sort_single_column(right_tail))
    return result


def _join_same_row(left_text: str, right_text: str) -> str:
    if not left_text:
        return right_text
    if not right_text:
        return left_text
    if _CJK_CHAR_RE.search(left_text[-1]) and _CJK_CHAR_RE.search(right_text[0]):
        return f"{left_text} {right_text}"
    return f"{left_text} {right_text}"


def lines_to_text(lines: Sequence[OcrLine]) -> str:
    """Convert ordered OCR lines into clean paragraph-aware plain text."""
    if not lines:
        return ""

    heights = [ln.height for ln in lines if ln.height > 2.0]
    median_h = statistics.median(heights) if heights else 16.0

    chunks: list[str] = [lines[0].text]
    prev = lines[0]

    for ln in lines[1:]:
        # Same visual row if vertically aligned and to the right of previous box.
        same_row = (
            abs(ln.cy - prev.cy) <= 0.52 * min(max(prev.height, 4.0), max(ln.height, 4.0))
            and ln.box[0] >= prev.box[0]
        )
        if same_row:
            chunks[-1] = _join_same_row(chunks[-1], ln.text)
        else:
            vertical_gap = ln.box[1] - prev.box[3]
            # Column jump (moving far upward) or large vertical gap -> blank line
            if ln.cy < prev.cy - median_h * 1.5 or vertical_gap > median_h * 1.45:
                chunks.append("")
            chunks.append(ln.text)
        prev = ln

    return "\n".join(chunks)
