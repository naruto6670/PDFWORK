"""Configuration and result data structures for PDFWork."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ConvertMode = Literal["layered", "vector"]
WhitenMode = Literal["auto", "strong", "off"]
ExportFormat = Literal["none", "md", "txt"]
Performance = Literal["auto", "cpu", "eco"]


def _validate_ocr(performance: Performance, threads: int | None) -> None:
    if performance not in ("auto", "cpu", "eco"):
        raise ValueError(f"Unknown performance mode: {performance}")
    if threads is not None and threads < 1:
        raise ValueError("ocr_threads must be positive")


def format_page_timing(elapsed: float, done: int, total: int) -> str:
    avg = elapsed / done
    eta = round(avg * (total - done))
    remaining = f"预计剩余 {eta // 60}:{eta % 60:02d}" if done < total else "正在保存"
    return f"平均 {avg:.2f} 秒/页，{remaining}"


@dataclass(slots=True)
class ConvertOptions:
    """Options controlling scanned PDF conversion."""

    mode: ConvertMode = "layered"
    dpi: int = 220
    whiten_mode: WhitenMode = "auto"
    deskew: bool = True
    skip_native: bool = True
    native_min_chars: int = 20
    keep_non_text_patches: bool = True
    compact: bool = False
    export_text: ExportFormat = "none"
    output_dir: Path | None = None
    recursive: bool = False
    force: bool = False
    performance: Performance = "auto"
    ocr_threads: int | None = None
    ocr_dpi: int | None = None
    cache_ocr: bool = False

    def __post_init__(self) -> None:
        _validate_ocr(self.performance, self.ocr_threads)
        if self.ocr_dpi is not None and not 72 <= self.ocr_dpi <= 600:
            raise ValueError("ocr_dpi must be between 72 and 600")
        if self.dpi < 72 or self.dpi > 600:
            raise ValueError(f"dpi must be between 72 and 600, got {self.dpi}")
        if self.native_min_chars < 0:
            raise ValueError(f"native_min_chars must be >= 0, got {self.native_min_chars}")
        if self.output_dir is not None and not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)


@dataclass(slots=True)
class PageOutcome:
    """Processing metadata for a single PDF page."""

    page_index: int
    source: Literal["native", "ocr"]
    text: str
    line_count: int = 0
    skew_angle: float = 0.0
    patch_count: int = 0
    backend: str = ""


@dataclass(slots=True)
class FileResult:
    """Result summary for converting one PDF file."""

    input_path: Path
    output_pdf: Path | None = None
    exported_text_path: Path | None = None
    total_pages: int = 0
    native_pages: int = 0
    ocr_pages: int = 0
    elapsed_seconds: float = 0.0
    cancelled: bool = False
    error: str | None = None
    pages: list[PageOutcome] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.error is None and not self.cancelled and self.output_pdf is not None
