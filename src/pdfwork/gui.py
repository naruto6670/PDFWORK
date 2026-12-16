"""Minimal Windows-native desktop GUI with drag-and-drop for PDFWork."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk

from pdfwork.config import ConvertOptions
from pdfwork.pipeline import convert_pdf_file, discover_pdf_files

_PERFORMANCE = {"自动（GPU 优先）": "auto", "均衡（CPU）": "cpu", "节能（CPU）": "eco"}

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    _HAS_DND = True
except Exception:
    DND_FILES = None
    TkinterDnD = None
    _HAS_DND = False


def _create_root() -> tuple[tk.Tk, bool]:
    """Create a TkinterDnD root window, falling back to standard Tk if tkdnd fails to load."""
    if _HAS_DND and TkinterDnD is not None:
        try:
            return TkinterDnD.Tk(), True
        except Exception:
            pass
    return tk.Tk(), False


class PdfWorkApp:
    """Minimal drag-and-drop GUI for batch converting scanned PDFs."""

    def __init__(self, root: tk.Tk, dnd_enabled: bool) -> None:
        self.root = root
        self.dnd_enabled = dnd_enabled
        self.root.title("PDFWork — 扫描 PDF 转原生白底黑字 PDF")
        self.root.geometry("880x740")
        self.root.minsize(760, 650)

        self.file_paths: list[Path] = []
        self.last_output_dir: Path | None = None
        self._cancel_event = threading.Event()
        self._worker: threading.Thread | None = None

        # Option variables
        self.mode_var = tk.StringVar(value="layered")
        self.whiten_var = tk.StringVar(value="auto")
        self.dpi_var = tk.IntVar(value=220)
        self.performance_var = tk.StringVar(value=next(iter(_PERFORMANCE)))
        self.ocr_dpi_var = tk.StringVar(value="跟随渲染")
        self.cache_ocr_var = tk.BooleanVar(value=False)
        self.skip_native_var = tk.BooleanVar(value=True)
        self.export_md_var = tk.BooleanVar(value=False)
        self.deskew_var = tk.BooleanVar(value=True)
        self.compact_var = tk.BooleanVar(value=False)
        self.recursive_var = tk.BooleanVar(value=True)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _performance_row(self, parent: ttk.Frame) -> ttk.Frame:
        row = ttk.Frame(parent)
        row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(row, text="性能模式：").pack(side=tk.LEFT)
        ttk.Combobox(
            row, textvariable=self.performance_var, values=tuple(_PERFORMANCE), state="readonly", width=18,
        ).pack(side=tk.LEFT, padx=(4, 16))
        return row

    def _build_ui(self) -> None:
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")

        container = ttk.Frame(self.root, padding=12)
        container.pack(fill=tk.BOTH, expand=True)

        # 1. Top drag-and-drop zone
        drop_text = (
            "将 PDF 文件或文件夹拖拽到这里\n（或点击下方按钮选择文件 / 文件夹）"
            if self.dnd_enabled
            else "点击下方按钮添加 PDF 文件或文件夹\n（当前环境未启用拖拽插件，已自动降级为标准文件选择）"
        )
        self.drop_zone = tk.Label(
            container,
            text=drop_text,
            bg="#f3f6fb",
            fg="#1f3b5c",
            relief=tk.GROOVE,
            bd=2,
            height=4,
            font=("Microsoft YaHei UI", 11),
            cursor="hand2",
        )
        self.drop_zone.pack(fill=tk.X, pady=(0, 8))
        self.drop_zone.bind("<Button-1>", lambda _e: self._add_files())

        if self.dnd_enabled and DND_FILES is not None:
            self.root.drop_target_register(DND_FILES)
            self.root.dnd_bind("<<Drop>>", self._on_drop)
            self.drop_zone.drop_target_register(DND_FILES)
            self.drop_zone.dnd_bind("<<Drop>>", self._on_drop)

        # 2. File list toolbar + listbox
        list_frame = ttk.LabelFrame(container, text="待转换队列", padding=8)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        btn_row = ttk.Frame(list_frame)
        btn_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(btn_row, text="添加 PDF 文件", command=self._add_files).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="添加文件夹", command=self._add_folder).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="移除选中", command=self._remove_selected).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="清空列表", command=self._clear_files).pack(side=tk.LEFT)
        self.count_label = ttk.Label(btn_row, text="共 0 个文件")
        self.count_label.pack(side=tk.RIGHT)

        lb_frame = ttk.Frame(list_frame)
        lb_frame.pack(fill=tk.BOTH, expand=True)
        self.listbox = tk.Listbox(lb_frame, selectmode=tk.EXTENDED, height=6)
        lb_scroll = ttk.Scrollbar(lb_frame, orient=tk.VERTICAL, command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=lb_scroll.set)
        self.listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        lb_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        if self.dnd_enabled and DND_FILES is not None:
            self.listbox.drop_target_register(DND_FILES)
            self.listbox.dnd_bind("<<Drop>>", self._on_drop)

        # 3. Options section
        opt_frame = ttk.LabelFrame(container, text="转换设置", padding=8)
        opt_frame.pack(fill=tk.X, pady=(0, 8))

        mode_row = ttk.Frame(opt_frame)
        mode_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(mode_row, text="转换模式：").pack(side=tk.LEFT)
        ttk.Radiobutton(
            mode_row,
            text="白底增强 + 隐藏文字层（推荐，保真公式/插图）",
            variable=self.mode_var,
            value="layered",
        ).pack(side=tk.LEFT, padx=(4, 14))
        ttk.Radiobutton(
            mode_row,
            text="纯矢量重建（含公式/插图贴片）",
            variable=self.mode_var,
            value="vector",
        ).pack(side=tk.LEFT)

        params_row = ttk.Frame(opt_frame)
        params_row.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(params_row, text="漂白强度：").pack(side=tk.LEFT)
        ttk.Combobox(
            params_row,
            textvariable=self.whiten_var,
            values=("auto", "strong", "off"),
            state="readonly",
            width=8,
        ).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Label(params_row, text="渲染 DPI：").pack(side=tk.LEFT)
        ttk.Spinbox(
            params_row,
            from_=150,
            to=350,
            increment=10,
            textvariable=self.dpi_var,
            width=6,
        ).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Checkbutton(params_row, text="递归扫描子目录", variable=self.recursive_var).pack(side=tk.LEFT)

        performance_row = self._performance_row(opt_frame)
        ttk.Label(performance_row, text="识别 DPI 上限：").pack(side=tk.LEFT)
        ttk.Combobox(
            performance_row, textvariable=self.ocr_dpi_var, values=("跟随渲染", "200", "180", "160"),
            state="readonly", width=10,
        ).pack(side=tk.LEFT, padx=(4, 16))
        ttk.Checkbutton(
            performance_row, text="本地缓存 OCR（中断后可复用）", variable=self.cache_ocr_var,
        ).pack(side=tk.LEFT)

        chk_row = ttk.Frame(opt_frame)
        chk_row.pack(fill=tk.X)
        ttk.Checkbutton(
            chk_row,
            text="智能保留已有原生文字页",
            variable=self.skip_native_var,
        ).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(
            chk_row,
            text="同步导出 .md 给 AI 读取",
            variable=self.export_md_var,
        ).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(
            chk_row,
            text="自动去歪斜",
            variable=self.deskew_var,
        ).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(
            chk_row,
            text="高压缩小体积（黑白文档推荐）",
            variable=self.compact_var,
        ).pack(side=tk.LEFT)

        # 4. Action buttons + progress bar
        act_row = ttk.Frame(container)
        act_row.pack(fill=tk.X, pady=(0, 6))
        self.start_btn = ttk.Button(act_row, text="开始转换", command=self._start_conversion)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.stop_btn = ttk.Button(act_row, text="停止", command=self._stop_conversion, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 8))
        self.open_dir_btn = ttk.Button(
            act_row,
            text="打开所在目录",
            command=self._open_output_dir,
            state=tk.DISABLED,
        )
        self.open_dir_btn.pack(side=tk.LEFT)

        self.status_label = ttk.Label(act_row, text="就绪")
        self.status_label.pack(side=tk.RIGHT)

        self.progress = ttk.Progressbar(container, mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X, pady=(0, 8))

        # 5. Status log
        log_frame = ttk.LabelFrame(container, text="处理日志", padding=6)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.log_text = scrolledtext.ScrolledText(log_frame, height=8, state=tk.DISABLED, font=("Consolas", 9))
        self.log_text.pack(fill=tk.BOTH, expand=True)

    def _append_log(self, msg: str) -> None:
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    def _enqueue_paths(self, raw_paths: list[str | Path]) -> None:
        discovered = discover_pdf_files(
            raw_paths,
            recursive=self.recursive_var.get(),
            skip_generated=True,
        )
        existing = {p.resolve() for p in self.file_paths}
        added = 0
        for p in discovered:
            if p not in existing:
                self.file_paths.append(p)
                existing.add(p)
                self.listbox.insert(tk.END, str(p))
                added += 1

        self.count_label.configure(text=f"共 {len(self.file_paths)} 个文件")
        if added > 0:
            self._append_log(f"已加入 {added} 个 PDF 文件（自动跳过 *_native.pdf）。")
        elif raw_paths:
            self._append_log("未发现新的可处理 PDF 文件。")

    def _on_drop(self, event: tk.Event) -> None:
        try:
            raw_items = list(self.root.tk.splitlist(event.data))
        except Exception:
            raw_items = [str(event.data).strip("{}")]
        self._enqueue_paths(raw_items)

    def _add_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="选择 PDF 文件",
            filetypes=[("PDF 文件", "*.pdf"), ("所有文件", "*.*")],
        )
        if paths:
            self._enqueue_paths(list(paths))

    def _add_folder(self) -> None:
        folder = filedialog.askdirectory(title="选择包含 PDF 的文件夹")
        if folder:
            self._enqueue_paths([folder])

    def _remove_selected(self) -> None:
        indices = list(self.listbox.curselection())
        for idx in reversed(indices):
            self.listbox.delete(idx)
            del self.file_paths[idx]
        self.count_label.configure(text=f"共 {len(self.file_paths)} 个文件")

    def _clear_files(self) -> None:
        self.listbox.delete(0, tk.END)
        self.file_paths.clear()
        self.count_label.configure(text="共 0 个文件")

    def _set_running(self, running: bool) -> None:
        self.start_btn.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.stop_btn.configure(state=tk.NORMAL if running else tk.DISABLED)
        if not running and self.last_output_dir is not None:
            self.open_dir_btn.configure(state=tk.NORMAL)

    def _start_conversion(self) -> None:
        if not self.file_paths:
            messagebox.showinfo("提示", "请先拖入或添加至少一个 PDF 文件。")
            return

        try:
            dpi = int(self.dpi_var.get())
        except Exception:
            dpi = 220

        opts = ConvertOptions(
            performance=_PERFORMANCE[self.performance_var.get()],
            ocr_dpi=int(self.ocr_dpi_var.get()) if self.ocr_dpi_var.get().isdigit() else None,
            cache_ocr=self.cache_ocr_var.get(),
            mode=self.mode_var.get(),  # type: ignore[arg-type]
            dpi=max(72, min(600, dpi)),
            whiten_mode=self.whiten_var.get(),  # type: ignore[arg-type]
            deskew=self.deskew_var.get(),
            compact=self.compact_var.get(),
            skip_native=self.skip_native_var.get(),
            force=not self.skip_native_var.get(),
            export_text="md" if self.export_md_var.get() else "none",
            recursive=self.recursive_var.get(),
        )

        queue_snapshot = list(self.file_paths)
        self._cancel_event.clear()
        self._set_running(True)
        self.progress.configure(value=0)
        self.status_label.configure(text="准备转换...")
        self._append_log(
            f"=== 开始批量转换 {len(queue_snapshot)} 个文件（模式={opts.mode}，漂白={opts.whiten_mode}，DPI={opts.dpi}） ==="
        )
        self._append_log(f"{self.performance_var.get()}，识别 DPI 上限 {self.ocr_dpi_var.get()}")
        if opts.cache_ocr:
            self._append_log("识别文字与坐标将保存在本机用户缓存目录。")

        self._worker = threading.Thread(
            target=self._run_worker,
            args=(queue_snapshot, opts),
            daemon=True,
        )
        self._worker.start()

    def _run_worker(self, files: list[Path], opts: ConvertOptions) -> None:
        total_files = len(files)
        ok_count = 0
        fail_count = 0

        for f_idx, pdf_path in enumerate(files):
            if self._cancel_event.is_set():
                break

            def _progress(name: str, done_p: int, total_p: int, msg: str) -> None:
                frac = (done_p / max(total_p, 1)) if total_p > 0 else 0.0
                overall = ((f_idx + frac) / max(total_files, 1)) * 100.0
                self.root.after(0, self._update_progress, overall, f"[{f_idx + 1}/{total_files}] {name}: {msg}")

            res = convert_pdf_file(
                pdf_path,
                opts,
                progress_callback=_progress,
                cancel_event=self._cancel_event,
            )

            if res.cancelled:
                self.root.after(0, self._append_log, f"[已取消] {pdf_path.name}")
                break

            if res.ok and res.output_pdf is not None:
                ok_count += 1
                self.last_output_dir = res.output_pdf.parent
                extra = f" + {res.exported_text_path.name}" if res.exported_text_path else ""
                summary = (
                    f"[完成] {pdf_path.name} -> {res.output_pdf.name}{extra} "
                    f"(原生 {res.native_pages} 页 / OCR {res.ocr_pages} 页，{res.elapsed_seconds:.1f}s)"
                )
                self.root.after(0, self._append_log, summary)
            else:
                fail_count += 1
                self.root.after(0, self._append_log, f"[失败] {pdf_path.name}: {res.error}")

        cancelled = self._cancel_event.is_set()
        final_msg = (
            f"已停止（完成 {ok_count} 个，失败 {fail_count} 个）"
            if cancelled
            else f"全部完成：成功 {ok_count} 个，失败 {fail_count} 个"
        )
        final_pct = self.progress["value"] if cancelled else 100.0
        self.root.after(0, self._finish_conversion, final_pct, final_msg)

    def _update_progress(self, pct: float, status: str) -> None:
        self.progress.configure(value=min(100.0, max(0.0, pct)))
        self.status_label.configure(text=status.rsplit(": ", 1)[-1])
        self._append_log("  " + status)

    def _finish_conversion(self, pct: float, status: str) -> None:
        self.progress.configure(value=pct)
        self.status_label.configure(text=status)
        self._append_log(f"=== {status} ===")
        self._set_running(False)

    def _stop_conversion(self) -> None:
        self._cancel_event.set()
        self.status_label.configure(text="正在停止（等待当前页完成）...")
        self.stop_btn.configure(state=tk.DISABLED)

    def _open_output_dir(self) -> None:
        target = self.last_output_dir
        if target is None and self.file_paths:
            target = self.file_paths[0].parent
        if target is None or not target.exists():
            return
        if sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            subprocess.Popen(["xdg-open", str(target)])

    def _on_close(self) -> None:
        self._cancel_event.set()
        self.root.destroy()


def main() -> None:
    # Guard against pythonw.exe where stdout/stderr can be None (e.g. for RapidOCR logging).
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    root, dnd_enabled = _create_root()
    PdfWorkApp(root, dnd_enabled=dnd_enabled)
    root.mainloop()


if __name__ == "__main__":
    main()
