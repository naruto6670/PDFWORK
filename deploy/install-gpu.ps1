param([string]$IndexUrl = 'https://pypi.org/simple')

$ErrorActionPreference = 'Stop'
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    $python = '.venv-gpu\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        uv venv .venv-gpu --python 3.12
        if ($LASTEXITCODE) { throw 'GPU environment creation failed.' }
    }
    # PyMuPDF and PDFWork both request the CPU wheel, which shares files with the GPU wheel.
    'onnxruntime' | uv pip install --python $python --excludes - --index-url $IndexUrl --link-mode copy -e . 'onnxruntime-gpu[cuda,cudnn]==1.32.0' 'rapidocr==3.10.1'
    if ($LASTEXITCODE) { throw 'GPU dependency installation failed.' }
    @'
import cv2
import numpy as np
from pdfwork.ocr_engine import recognize_with_backend

page = np.full((240, 840, 3), 255, np.uint8)
cv2.putText(page, "PDFWORK 2026", (70, 145), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 5)
lines, backend = recognize_with_backend(page)
if "CUDA" not in backend or not lines:
    raise SystemExit("CUDA OCR check failed. CPU environment unchanged.")
print("CUDA OCR check passed.")
'@ | & $python -
    if ($LASTEXITCODE) { throw 'GPU verification failed.' }
    Set-Content -LiteralPath '.venv-gpu\pdfwork-ready' -Encoding ascii -Value 'CUDA'
} finally {
    Pop-Location
}
