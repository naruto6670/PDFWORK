@echo off
setlocal
cd /d "%~dp0"
if exist ".venv-gpu\pdfwork-ready" if exist ".venv-gpu\Scripts\pythonw.exe" (
    start "" ".venv-gpu\Scripts\pythonw.exe" -m pdfwork.gui
    exit /b 0
)
if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" -m pdfwork.gui
    exit /b 0
)
uv run --no-sync pdfwork-gui
if errorlevel 1 (
    echo.
    echo [PDFWork] Launch failed. Please run: uv sync
    pause
)
