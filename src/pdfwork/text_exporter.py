"""Export extracted / OCR page texts to Markdown (.md) or plain text (.txt) for AI reading."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from pdfwork.config import ExportFormat, PageOutcome


def format_pages_as_markdown(source_name: str, pages: Sequence[PageOutcome]) -> str:
    """Format per-page outcomes into a clean Markdown document."""
    parts: list[str] = [f"# {source_name}", ""]
    for outcome in pages:
        tag = "原生文字" if outcome.source == "native" else "OCR 识别"
        parts.append(f"## Page {outcome.page_index + 1} ({tag})")
        parts.append("")
        body = outcome.text.strip()
        if body:
            parts.append(body)
        else:
            parts.append("*(空白或无识别文本)*")
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def format_pages_as_text(source_name: str, pages: Sequence[PageOutcome]) -> str:
    """Format per-page outcomes into a clean plain-text document."""
    parts: list[str] = [f"=== {source_name} ===", ""]
    for outcome in pages:
        parts.append(f"--- Page {outcome.page_index + 1} ---")
        body = outcome.text.strip()
        if body:
            parts.append(body)
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def export_document_text(
    output_pdf_path: Path,
    source_name: str,
    pages: Sequence[PageOutcome],
    fmt: ExportFormat,
) -> Path | None:
    """Write a companion ``.md`` or ``.txt`` file next to ``output_pdf_path``."""
    if fmt == "none":
        return None

    if fmt == "md":
        target = output_pdf_path.with_suffix(".md")
        content = format_pages_as_markdown(source_name, pages)
    elif fmt == "txt":
        target = output_pdf_path.with_suffix(".txt")
        content = format_pages_as_text(source_name, pages)
    else:
        raise ValueError(f"Unsupported export format: {fmt}")

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return target
