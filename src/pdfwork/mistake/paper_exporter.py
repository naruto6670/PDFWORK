"""Export selected mistakes into clean printable white-background PDF papers (questions & answers)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any, Sequence

import pymupdf
from PIL import Image

from pdfwork.pdf_builder import resolve_cjk_font_path, save_optimized_pdf

_PAGE_W = 595.0  # A4 width in pt
_PAGE_H = 842.0  # A4 height in pt
_MARGIN_X = 42.0
_MARGIN_TOP = 44.0
_MARGIN_BOTTOM = 44.0
_CONTENT_W = _PAGE_W - 2.0 * _MARGIN_X


def _register_font(page: pymupdf.Page, font_path: Path | None) -> tuple[str, pymupdf.Font]:
    if font_path is not None:
        font_str = str(font_path)
        page.insert_font(fontname="paper_cjk", fontfile=font_str)
        return "paper_cjk", pymupdf.Font(fontfile=font_str)
    return "china-s", pymupdf.Font("china-s")


def _wrap_text(text: str, font_obj: pymupdf.Font, fontsize: float, max_width: float) -> list[str]:
    """Wrap CJK/English text cleanly to fit ``max_width`` in PDF points."""
    wrapped: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        if not line:
            wrapped.append("")
            continue
        cur = ""
        for ch in line:
            trial = cur + ch
            if cur and font_obj.text_length(trial, fontsize=fontsize) > max_width:
                wrapped.append(cur)
                cur = ch
            else:
                cur = trial
        if cur:
            wrapped.append(cur)
    return wrapped


def _image_fitted_size(img_path: Path, max_w: float, max_h: float) -> tuple[float, float]:
    with Image.open(img_path) as im:
        iw, ih = im.size
    if iw <= 0 or ih <= 0:
        return max_w, 80.0
    # Convert 240 DPI crop pixels to natural pt (72/240 = 0.3), then clamp to available width/height
    nat_w = iw * 0.34
    nat_h = ih * 0.34
    scale = min(1.0, max_w / nat_w, max_h / nat_h)
    # If very small image, allow modest upscaling up to 1.25x while respecting max_w/max_h
    if nat_w < max_w * 0.45:
        scale = min(1.25, max_w / nat_w, max_h / nat_h)
    return nat_w * scale, nat_h * scale


class _PaperWriter:
    """Paginated white-background A4 PDF writer."""

    def __init__(self, title: str, subtitle: str) -> None:
        self.doc = pymupdf.open()
        self.font_path = resolve_cjk_font_path()
        self.title = title
        self.subtitle = subtitle
        self.page: pymupdf.Page
        self.fontname: str
        self.font_obj: pymupdf.Font
        self.y = _MARGIN_TOP
        self._new_page(is_first=True)

    def _new_page(self, *, is_first: bool = False) -> None:
        self.page = self.doc.new_page(width=_PAGE_W, height=_PAGE_H)
        self.fontname, self.font_obj = _register_font(self.page, self.font_path)
        self.y = _MARGIN_TOP

        if is_first:
            self.page.insert_text(
                pymupdf.Point(_MARGIN_X, self.y + 18),
                self.title,
                fontsize=18,
                fontname=self.fontname,
                color=(0.08, 0.08, 0.08),
            )
            self.y += 28
            self.page.insert_text(
                pymupdf.Point(_MARGIN_X, self.y + 11),
                self.subtitle,
                fontsize=9.5,
                fontname=self.fontname,
                color=(0.38, 0.38, 0.38),
            )
            self.y += 20
            self.page.draw_line(
                pymupdf.Point(_MARGIN_X, self.y),
                pymupdf.Point(_PAGE_W - _MARGIN_X, self.y),
                color=(0.75, 0.75, 0.75),
                width=0.8,
            )
            self.y += 14

    def ensure_space(self, needed_h: float) -> None:
        if self.y + needed_h > _PAGE_H - _MARGIN_BOTTOM and self.y > _MARGIN_TOP + 20:
            self._new_page(is_first=False)

    def write_heading(self, text: str) -> None:
        self.ensure_space(26)
        rect = pymupdf.Rect(_MARGIN_X, self.y, _PAGE_W - _MARGIN_X, self.y + 20)
        self.page.draw_rect(rect, color=(0.88, 0.90, 0.94), fill=(0.95, 0.97, 0.99), width=0.5)
        self.page.insert_text(
            pymupdf.Point(_MARGIN_X + 6, self.y + 14),
            text,
            fontsize=10.5,
            fontname=self.fontname,
            color=(0.1, 0.16, 0.28),
        )
        self.y += 26

    def write_image(self, img_path: Path, max_h: float = 520.0) -> None:
        if not img_path.is_file():
            return
        w_pt, h_pt = _image_fitted_size(img_path, _CONTENT_W, max_h)
        self.ensure_space(h_pt + 10)
        rect = pymupdf.Rect(_MARGIN_X, self.y, _MARGIN_X + w_pt, self.y + h_pt)
        self.page.insert_image(rect, filename=str(img_path))
        self.y += h_pt + 10

    def write_paragraph(self, text: str, *, fontsize: float = 9.8, color=(0.12, 0.12, 0.12)) -> None:
        if not text.strip():
            return
        line_h = fontsize * 1.48
        for line in _wrap_text(text, self.font_obj, fontsize, _CONTENT_W):
            self.ensure_space(line_h + 2)
            if line:
                self.page.insert_text(
                    pymupdf.Point(_MARGIN_X, self.y + fontsize),
                    line,
                    fontsize=fontsize,
                    fontname=self.fontname,
                    color=color,
                )
            self.y += line_h
        self.y += 4

    def add_workspace_gap(self, space_pt: float) -> None:
        if space_pt <= 0:
            return
        if self.y + space_pt > _PAGE_H - _MARGIN_BOTTOM:
            # Fill remainder of page cleanly; next item starts on new page
            self.y = _PAGE_H - _MARGIN_BOTTOM
        else:
            self.y += space_pt

    def save(self, output_path: Path) -> Path:
        # Stamp subtle page numbers at bottom center
        total = len(self.doc)
        for idx, pg in enumerate(self.doc):
            fname, _ = _register_font(pg, self.font_path)
            pg.insert_text(
                pymupdf.Point(_PAGE_W * 0.5 - 16, _PAGE_H - 20),
                f"{idx + 1} / {total}",
                fontsize=8.5,
                fontname=fname,
                color=(0.45, 0.45, 0.45),
            )
        save_optimized_pdf(self.doc, output_path)
        self.doc.close()
        return output_path


def _format_meta_header(idx: int, item: dict[str, Any]) -> str:
    parts = [f"第 {idx} 题", f"[{item.get('subject_name') or '未分类'}]"]
    if item.get("chapter"):
        parts.append(str(item["chapter"]))
    if item.get("error_reason"):
        parts.append(f"错因：{item['error_reason']}")
    if item.get("tags"):
        parts.append(" / ".join(item["tags"][:3]))
    return "  ".join(parts)


def export_question_paper(
    mistakes: Sequence[dict[str, Any]],
    data_dir: Path,
    output_path: Path,
    *,
    title: str = "PDFWork 错题重做卷",
    answer_space_pt: float = 120.0,
) -> Path:
    """Export clean white-background printable question paper without answers."""
    if not mistakes:
        raise ValueError("请至少勾选一道错题")

    subtitle = f"生成日期：{date.today().isoformat()}   |   共 {len(mistakes)} 题   |   无答案重做版"
    writer = _PaperWriter(title, subtitle)

    for idx, item in enumerate(mistakes, start=1):
        writer.ensure_space(120)
        writer.write_heading(_format_meta_header(idx, item))
        q_rel = item.get("question_img") or ""
        q_path = (data_dir / q_rel) if q_rel else None
        if q_path and q_path.is_file():
            writer.write_image(q_path, max_h=480.0)
        elif item.get("question_text"):
            writer.write_paragraph(item["question_text"], fontsize=10.5)
        writer.add_workspace_gap(answer_space_pt)

    return writer.save(output_path)


def export_answer_paper(
    mistakes: Sequence[dict[str, Any]],
    data_dir: Path,
    output_path: Path,
    *,
    title: str = "PDFWork 错题解析卷",
) -> Path:
    """Export companion answer & AI derivation booklet for the selected mistakes."""
    if not mistakes:
        raise ValueError("请至少勾选一道错题")

    subtitle = f"生成日期：{date.today().isoformat()}   |   共 {len(mistakes)} 题   |   答案与解析版"
    writer = _PaperWriter(title, subtitle)

    for idx, item in enumerate(mistakes, start=1):
        writer.ensure_space(90)
        writer.write_heading(_format_meta_header(idx, item))

        a_rel = item.get("answer_img") or ""
        a_path = (data_dir / a_rel) if a_rel else None
        has_any = False
        if a_path and a_path.is_file():
            writer.write_paragraph("【原书参考答案】", fontsize=9.5, color=(0.15, 0.32, 0.58))
            writer.write_image(a_path, max_h=460.0)
            has_any = True

        if item.get("answer_text"):
            writer.write_paragraph(f"【文字答案】\n{item['answer_text']}", fontsize=9.8)
            has_any = True

        if item.get("ai_analysis"):
            writer.write_paragraph("【AI 分步解析】", fontsize=9.5, color=(0.15, 0.32, 0.58))
            writer.write_paragraph(item["ai_analysis"], fontsize=9.5)
            has_any = True

        if item.get("user_note"):
            writer.write_paragraph(f"【个人复盘笔记】\n{item['user_note']}", fontsize=9.5, color=(0.35, 0.22, 0.08))
            has_any = True

        if not has_any:
            writer.write_paragraph("（本题暂未绑定答案或生成 AI 解析）", fontsize=9.5, color=(0.5, 0.5, 0.5))

        writer.add_workspace_gap(18)

    return writer.save(output_path)
