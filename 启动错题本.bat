@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pdfwork.mistake.server --host 127.0.0.1 --port 8765
    goto :done
)
uv run --no-sync pdfwork web --host 127.0.0.1 --port 8765
:done
if errorlevel 1 (
    echo.
    echo [PDFWork] Web server exited with error. Please run: uv sync
    pause
)
