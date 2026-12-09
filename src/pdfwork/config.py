"""Configuration and result data structures for PDFWork."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

ConvertMode = Literal["layered", "vector"]
WhitenMode = Literal["auto", "strong", "off"]
ExportFormat = Literal["none", "md", "txt"]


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

    def __post_init__(self) -> None:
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
