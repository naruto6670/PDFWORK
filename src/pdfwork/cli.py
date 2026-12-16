"""Command-line interface for PDFWork."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from pdfwork import __version__
from pdfwork.config import ConvertOptions
from pdfwork.pipeline import convert_batch, discover_pdf_files


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdfwork",
        description="轻量级扫描 PDF 转原生 PDF 工具（白底黑字 / 字符可选中 / AI 可直接读取）",
    )
    parser.add_argument("-V", "--version", action="version", version=f"pdfwork {__version__}")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # convert subcommand
    conv = subparsers.add_parser(
        "convert",
        help="将单个或多个扫描 PDF（或文件夹）转换为白底黑字原生 PDF",
    )
    conv.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="输入 PDF 文件或目录路径（可传多个）",
    )
    conv.add_argument(
        "--mode",
        choices=("layered", "vector"),
        default="layered",
        help="转换模式：layered=白底增强+隐藏文字层（默认，保真公式插图）；vector=纯矢量重建+图/公式贴片",
    )
    conv.add_argument(
        "--export",
        dest="export_text",
        choices=("none", "md", "txt"),
        default="none",
        help="同步导出纯文本文件供 AI 读取（默认 none）",
    )
    conv.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="扫描页渲染分辨率 DPI（默认 220，范围 72-600）",
    )
    conv.add_argument(
        "--whiten",
        dest="whiten_mode",
        choices=("auto", "strong", "off"),
        default="auto",
        help="白底黑字增强模式：auto（默认柔和保真）/ strong（极净高对比）/ off（保留原图色彩）",
    )
    conv.add_argument(
        "--compact",
        action="store_true",
        help="高压缩小体积模式：白底扫描页以 1-bit 黑白二值流压缩嵌入，大幅缩小 PDF 体积（适合纯黑白文字/书籍）",
    )
    conv.add_argument(
        "--no-deskew",
        action="store_true",
        help="关闭轻度歪斜自动纠偏",
    )
    conv.add_argument(
        "--no-patches",
        action="store_true",
        help="仅在 vector 模式下生效：不保留非文本区域的公式/插图贴片",
    )
    conv.add_argument(
        "--force",
        action="store_true",
        help="强制重识别已有原生文字的页面（默认智能直通保留原页）",
    )
    conv.add_argument(
        "--native-min-chars",
        type=int,
        default=20,
        help="判定为原生文字页的最小有效字符数（默认 20）",
    )
    conv.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="输出目录（默认保存在原 PDF 同级目录，命名为 *_native.pdf）",
    )
    conv.add_argument(
        "--recursive",
        "-r",
        action="store_true",
        help="当输入包含目录时，递归扫描子目录中的 PDF",
    )

    conv.add_argument(
        "--performance", choices=("auto", "cpu", "eco"), default="auto",
        help="auto 优先 CUDA，cpu 均衡模式，eco 节能模式",
    )
    conv.add_argument("--ocr-threads", type=int, help="OCR CPU 线程数（均衡最多 8，节能最多 2）")
    conv.add_argument("--ocr-dpi", type=int, help="只限制识别 DPI，不降低输出底图 DPI（默认跟随渲染）")
    conv.add_argument("--cache-ocr", action="store_true", help="在用户缓存目录保存 OCR 文字和坐标，重复转换时复用")

    # gui subcommand
    subparsers.add_parser("gui", help="启动桌面拖拽图形界面")

    # web subcommand
    web = subparsers.add_parser("web", help="启动本地/远程 AI 错题管理系统 Web 服务")
    web.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，远程访问填 0.0.0.0）")
    web.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    web.add_argument("--data-dir", type=Path, default=None, help="错题数据与配置文件目录（默认 ./data）")
    web.add_argument("--no-browser", action="store_true", help="启动后不自动打开系统浏览器")

    return parser


def _run_convert(args: argparse.Namespace) -> int:
    opts = ConvertOptions(
        mode=args.mode,
        dpi=args.dpi,
        whiten_mode=args.whiten_mode,
        deskew=not args.no_deskew,
        skip_native=not args.force,
        native_min_chars=args.native_min_chars,
        keep_non_text_patches=not args.no_patches,
        compact=args.compact,
        export_text=args.export_text,
        output_dir=args.output_dir,
        recursive=args.recursive,
        force=args.force,
        performance=args.performance,
        ocr_threads=args.ocr_threads,
        ocr_dpi=args.ocr_dpi,
        cache_ocr=args.cache_ocr,
    )

    files = discover_pdf_files(args.inputs, recursive=opts.recursive, skip_generated=True)
    if not files:
        print("未找到可处理的 PDF 文件（已自动跳过 *_native.pdf）。", file=sys.stderr)
        return 1

    print(
        f"共发现 {len(files)} 个 PDF 文件 | 模式={opts.mode} | 漂白={opts.whiten_mode} | DPI={opts.dpi}"
    )

    def _on_progress(filename: str, done: int, total: int, message: str) -> None:
        print(f"  [{filename}] {message}")

    results = convert_batch(files, opts, progress_callback=_on_progress)

    ok_count = 0
    fail_count = 0
    for res in results:
        if res.ok:
            ok_count += 1
            extra = f" + {res.exported_text_path.name}" if res.exported_text_path else ""
            print(
                f"[成功] {res.input_path.name} -> {res.output_pdf.name}{extra} "
                f"(原生保留 {res.native_pages} 页 / OCR {res.ocr_pages} 页，耗时 {res.elapsed_seconds:.1f}s)"
            )
        else:
            fail_count += 1
            print(f"[失败] {res.input_path.name}: {res.error}", file=sys.stderr)

    print(f"处理完成：成功 {ok_count} 个，失败 {fail_count} 个。")
    return 0 if fail_count == 0 else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "ocr_threads", None) is not None and args.ocr_threads < 1:
        parser.error("--ocr-threads 必须为正整数")
    if getattr(args, "ocr_dpi", None) is not None and not 72 <= args.ocr_dpi <= 600:
        parser.error("--ocr-dpi 必须在 72 到 600 之间")

    if args.command == "gui":
        from pdfwork.gui import main as gui_main

        gui_main()
        return 0
    if args.command == "web":
        from pdfwork.mistake.server import run_server

        run_server(
            host=args.host,
            port=args.port,
            data_dir=args.data_dir,
            open_browser=not args.no_browser,
        )
        return 0
    if args.command == "convert":
        return _run_convert(args)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
