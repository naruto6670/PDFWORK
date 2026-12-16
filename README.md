# PDFWork — 轻量级扫描 PDF 转原生 PDF 工具

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform: Windows](https://img.shields.io/badge/Platform-Windows-0078D6.svg)](#)

一款支持 **CPU 和 NVIDIA CUDA 加速** 的 PDF 转换工具，将图片扫描件（中英混排、灰底阴影、折痕、轻度歪斜、双栏论文、表格、数学公式）批量转换为 **白底黑字、字符可选中复制、AI 可直接读取正文** 的原生 PDF。

## 核心特性

- **双转换模式**：
  - **`layered`（默认推荐）**：对扫描页做光照均衡漂白（去除灰底与折痕阴影，保持平滑抗锯齿白底黑字）和轻度纠偏，叠加宽度对齐的透明 CJK 原生文字层；100% 保留数学公式、插图与表格原貌，同时支持顺畅划词、搜索与复制。
  - **`vector`（纯矢量重建）**：在纯白底板上重绘原生黑色矢量正文，并自动将未落入文本识别框的数学公式、插图与表格线框裁剪为干净白底贴片贴回原位。
- **混合 PDF 智能直通**：自动检测每一页是否已具备足够原生文字，已有原生文字的页面原样复制不降质（传入 `--force` 可强制重识别）。
- **双栏版面阅读顺序重排**：自动识别双栏文档中的中缝与通栏标题/页脚，按“标题 → 左栏 → 右栏 → 页脚”自然顺序排布隐藏文字层与导出文本。
- **一键导出 AI 纯文本**：支持同步输出同名 `.md` 或 `.txt` 文件，直接投喂给大模型或知识库。
- **本地 OCR** 使用 PyMuPDF、RapidOCR、ONNX Runtime 和 OpenCV。基础环境支持 CPU，Windows 用户可单独安装 CUDA 环境。首次运行按需下载 OCR 模型，之后识别可离线运行。
- **CLI + 桌面拖拽双入口**：提供完整命令行工具与极简 Windows 拖拽小窗口，支持直接拖入多个 PDF 或文件夹批量处理。

## 工作流程

```mermaid
flowchart TD
    A["输入 PDF / 文件夹"] --> B["检测页面是否已有原生文字"]
    B -- "已有足够原生文字 (且未开启 --force)" --> C["原样直通复制到输出 PDF"]
    B -- "图片扫描页" --> D["PyMuPDF 高清渲染"]
    D --> E["光照均衡漂白 (白底黑字) + 轻度纠偏"]
    E --> F["RapidOCR (ONNX CPU / CUDA) 识别 + 双栏顺序重排"]
    F --> G{"转换模式"}
    G -- "layered (默认)" --> H["白底增强底图 + 透明对齐 CJK 文字层"]
    G -- "vector (可选)" --> I["纯白底原生矢量黑字 + 公式/插图贴片"]
    C & H & I --> J["字体子集化 + deflate 压缩保存 *_native.pdf"]
    F --> K["可选同步导出 .md / .txt 供 AI 读取"]
```

## 快速开始

### 环境要求

- Windows 10 / 11（其他平台亦可通过 CLI 运行）
- Python `>= 3.12`
- [`uv`](https://docs.astral.sh/uv/) 包管理器

### 安装依赖

```powershell
git clone https://github.com/naruto6670/PDFWORK.git
cd PDFWORK
uv sync
```

> 国内网络环境下可指定镜像源加速安装：
> ```powershell
> uv sync --default-index https://pypi.tuna.tsinghua.edu.cn/simple
> ```

### Windows 可选 GPU 加速

有支持 CUDA 13 的 NVIDIA 驱动时，在项目根目录运行以下 PowerShell 脚本。首次安装需要下载约 1.2 GiB 运行库，脚本使用独立的 `.venv-gpu`，并用测试图验证识别。

```powershell
.\deploy\install-gpu.ps1
```

验证通过后，双击 `启动工具.bat` 会优先使用 GPU 环境。命令行请使用下方的解释器，普通 `uv run` 仍使用基础 CPU 环境。两个 ONNX Runtime 包共享文件，维护 GPU 环境时请用上述脚本，避免混装。

```powershell
.\.venv-gpu\Scripts\python.exe -m pdfwork.cli convert .\scanned.pdf --performance auto
```

| 性能模式 | 运行方式 |
| --- | --- |
| 自动（GPU 优先） `auto` | 使用 CUDA，缺少支持时用 CPU。GPU 初始化或推理失败时用 CPU 重试本页，本次运行后续页面沿用 CPU。 |
| 均衡（CPU） `cpu` | 默认最多 8 个推理线程，可用 `--ocr-threads` 调整。 |
| 节能（CPU） `eco` | 默认最多 2 个推理线程，PDF 转换不预读下一页。 |

扫描 PDF 的自动和均衡模式会在识别当前页时准备下一页。超大页面会暂停预读以限制内存。日志显示实际识别设备和平均页耗时，剩余时间估算不含最终保存。

默认保持识别分辨率。可用 `--ocr-dpi 180` 限制识别输入尺寸，输出底图仍按原有策略生成。小字和公式可能受影响，建议先抽查。

勾选“本地缓存 OCR”或传入 `--cache-ocr` 后，转换扫描 PDF 会将识别文字和坐标以明文 JSON 保存在 `%LOCALAPPDATA%\PDFWork\ocr`。默认关闭。中断后用相同设置重新转换可复用已缓存的识别结果，仍会重新渲染和组装 PDF。关闭选项会跳过缓存读写，删除此目录可清空缓存。

### 使用方式 1：桌面拖拽窗口（扫描 PDF 净化转换）

直接双击项目根目录的 `启动工具.bat`，或在终端执行：

```powershell
uv run pdfwork-gui
```

支持直接将单个/多个 PDF 文件或整个文件夹拖入窗口，支持切换模式、调整漂白强度与 DPI、勾选同步导出 `.md`、高压缩小体积模式，以及中途停止。

### 使用方式 2：AI 错题管理系统（本地 / 远程 Web）

面向**高等数学、线性代数、英语、电子专业课**的本地/远程错题管理 Web 应用，复用 PDFWork 漂白与 OCR 引擎：
- **混合入库**：网页翻阅白底净化后的 PDF，鼠标拖框选错题（支持跨页/双栏多框合并、题干与原书答案分别框选）、一键自动识别题号框，或直接 `Ctrl+V` 粘贴截图/拍照入库；
- **多厂商 AI 双槽位**：支持 DeepSeek / 通义千问 Qwen-VL / 智谱 GLM-4V / Kimi / 硅基流动 / Google Gemini / OpenAI / Anthropic Claude / 本地 Ollama，可将「看图识公式/电路图」与「纯文本追问」分配给不同模型，并渲染 KaTeX 数学公式；
- **遗忘曲线复习 & 白底组卷**：内置 SM-2 复习队列，支持按科目/章节/错因筛选并一键导出**无答案白底重做卷 PDF** 与 **配套解析卷 PDF**。

**Windows 本机启动**：双击根目录 `启动错题本.bat`，或在终端执行：

```powershell
uv run pdfwork web
```

**Linux / WSL2 注册为 `systemd` 系统服务（支持平板/手机/Tailscale 远程访问）**：

```bash
git clone https://github.com/naruto6670/PDFWORK.git ~/PDFWORK
cd ~/PDFWORK
bash deploy/install-linux-service.sh --port 8765 --password "你的访问密码" --mirror
```

> 个人数据、导入的 PDF、单题切图、SQLite 数据库与 AI 密钥均保存在 `data/` 目录（已在 `.gitignore` 排除，不会提交到 Git）。

### 使用方式 3：命令行 (CLI)

```powershell
# 查看帮助
uv run pdfwork --help
uv run pdfwork convert --help

# 默认模式（白底增强 + 隐藏文字层），在原文件同目录输出 *_native.pdf（不覆盖原文件）
uv run pdfwork convert ./scanned.pdf

# 批量递归转换整个目录，并同步导出 .md 供 AI 直接读取
uv run pdfwork convert ./docs --recursive --export md

# 纯矢量重建模式（强力漂白 + 保留公式/插图贴片）
uv run pdfwork convert ./paper.pdf --mode vector --whiten strong

# 输出到指定目录，并强制重识别已有原生文字的页面
uv run pdfwork convert ./mixed.pdf --output-dir ./out --force

# 通过子命令启动图形界面
uv run pdfwork gui
```

### 常用 CLI 参数说明

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--mode` | `layered` | `layered`（白底增强+隐藏文字层）/ `vector`（纯矢量正文+非文本贴片） |
| `--whiten` | `auto` | `auto`（柔和去阴影）/ `strong`（极净高对比）/ `off`（保留原图色彩） |
| `--dpi` | `220` | 扫描页渲染清晰度（范围 `72`–`600`） |
| `--export` | `none` | `none` / `md` / `txt`，同步导出纯文本供 AI 读取 |
| `--compact` | 关闭 | 高压缩小体积模式（1-bit 黑白压缩流，纯黑白书籍/讲义可再缩小 5–10 倍） |
| `--no-deskew` | 关闭 | 禁用自动轻度歪斜纠偏 |
| `--no-patches` | 关闭 | 仅 `vector` 模式下禁用公式/插图贴片保留 |
| `--force` | 关闭 | 强制重识别已有原生文字的页面 |
| `--output-dir` | 原目录 | 指定输出目录（默认同目录输出 `*_native.pdf`） |
| `--recursive`, `-r` | 关闭 | 输入为文件夹时递归扫描子目录（自动跳过 `*_native.pdf`） |

## 开发与测试

```powershell
uv sync --extra dev
uv run pytest -v
```

## 项目结构

```text
PDFWORK/
├── pyproject.toml            # 项目配置与依赖声明
├── 启动工具.bat               # Windows 一键双击无黑框启动脚本
├── src/pdfwork/
│   ├── config.py             # 转换配置与统计数据结构
│   ├── pdf_inspector.py      # 原生文字页 vs 扫描页智能分类
│   ├── preprocess.py         # 光照均衡白底增强与轻度纠偏
│   ├── ocr_engine.py         # RapidOCR 封装与双栏阅读顺序重排
│   ├── pdf_builder.py        # 双层 / 纯矢量 PDF 重建与字体子集化
│   ├── text_exporter.py      # Markdown / TXT 导出器
│   ├── pipeline.py           # 批量目录扫描与端到端转换流水线
│   ├── cli.py                # 命令行入口 (pdfwork)
│   └── gui.py                # Tkinter + tkinterdnd2 桌面拖拽界面 (pdfwork-gui)
└── tests/
    ├── test_preprocess.py    # 图像漂白、纠偏与双栏排序单元测试
    └── test_pipeline.py      # 端到端集成测试
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
