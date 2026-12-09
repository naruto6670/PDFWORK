"""Local / remote AI-powered Mistake Management System built on PDFWork."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_data_dir(explicit: Path | str | None = None) -> Path:
    """Resolve and ensure the local data directory structure exists."""
    if explicit is not None:
        base = Path(explicit).expanduser().resolve()
    elif env_dir := os.environ.get("PDFWORK_DATA_DIR"):
        base = Path(env_dir).expanduser().resolve()
    else:
        base = (Path.cwd() / "data").resolve()

    for sub in ("pdfs", "crops", "cache", "exports"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base
