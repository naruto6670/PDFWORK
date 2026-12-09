#!/usr/bin/env bash
set -euo pipefail

# One-click installer for PDFWork AI Mistake Web Service on Linux / WSL2 (systemd)
# Usage:
#   bash deploy/install-linux-service.sh [--port 8765] [--password "your-secret"] [--mirror]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
SERVICE_NAME="pdfwork-web"
RUN_USER="${SUDO_USER:-$(id -un)}"
RUN_GROUP="$(id -gn "${RUN_USER}")"
PORT="8765"
ACCESS_PASSWORD=""
USE_MIRROR="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port)
      PORT="$2"; shift 2 ;;
    --password)
      ACCESS_PASSWORD="$2"; shift 2 ;;
    --mirror)
      USE_MIRROR="1"; shift ;;
    *)
      echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

echo "[1/5] Checking project directory: ${PROJECT_DIR}"
if [[ "${PROJECT_DIR}" == /mnt/* ]]; then
  echo "WARNING: Project is inside /mnt/ (Windows 9P mount). For best SQLite WAL reliability on WSL2,"
  echo "         copy/clone the repo to Linux ext4 (e.g. ~/PDFWORK) before registering systemd!"
fi

UV_BIN="$(command -v uv || true)"
if [[ -z "${UV_BIN}" && -x "${HOME}/.local/bin/uv" ]]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
if [[ -z "${UV_BIN}" ]]; then
  echo "ERROR: 'uv' not found. Install it first: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

echo "[2/5] Syncing Python dependencies via ${UV_BIN}..."
cd "${PROJECT_DIR}"
if [[ "${USE_MIRROR}" == "1" ]]; then
  "${UV_BIN}" sync --default-index https://pypi.tuna.tsinghua.edu.cn/simple
else
  "${UV_BIN}" sync
fi

echo "[3/5] Checking Chinese font availability..."
if command -v fc-list >/dev/null 2>&1 && [[ -z "$(fc-list :lang=zh 2>/dev/null | head -n 1)" ]]; then
  echo "  NOTE: No Chinese font detected. For crisp Chinese PDF export, install one via:"
  echo "        sudo apt update && sudo apt install -y fonts-noto-cjk"
else
  echo "  Chinese font OK."
fi

DATA_DIR="${PROJECT_DIR}/data"
mkdir -p "${DATA_DIR}"
ENV_FILE="${DATA_DIR}/service.env"

echo "[4/5] Writing environment file: ${ENV_FILE}"
{
  echo "PDFWORK_DATA_DIR=${DATA_DIR}"
  echo "PDFWORK_HOST=0.0.0.0"
  echo "PDFWORK_PORT=${PORT}"
  if [[ -n "${ACCESS_PASSWORD}" ]]; then
    echo "PDFWORK_ACCESS_PASSWORD=${ACCESS_PASSWORD}"
  fi
} > "${ENV_FILE}"
chmod 600 "${ENV_FILE}"

TMP_UNIT="$(mktemp)"
sed \
  -e "s|__USER__|${RUN_USER}|g" \
  -e "s|__GROUP__|${RUN_GROUP}|g" \
  -e "s|__WORKDIR__|${PROJECT_DIR}|g" \
  -e "s|__DATA_DIR__|${DATA_DIR}|g" \
  -e "s|__ENV_FILE__|${ENV_FILE}|g" \
  -e "s|__PORT__|${PORT}|g" \
  "${SCRIPT_DIR}/pdfwork-web.service" > "${TMP_UNIT}"

echo "[5/5] Installing and starting systemd service: ${SERVICE_NAME}.service"
sudo cp "${TMP_UNIT}" "/etc/systemd/system/${SERVICE_NAME}.service"
rm -f "${TMP_UNIT}"
sudo systemctl daemon-reload
sudo systemctl enable --now "${SERVICE_NAME}.service"

echo ""
echo "=========================================="
echo "PDFWork AI Mistake Web Service is running!"
echo "  Local URL : http://127.0.0.1:${PORT}"
if command -v hostname >/dev/null 2>&1; then
  echo "  Host IPs  : $(hostname -I 2>/dev/null || true)"
fi
echo "  Status    : sudo systemctl status ${SERVICE_NAME}"
echo "  Logs      : journalctl -u ${SERVICE_NAME} -f"
echo "  Env file  : ${ENV_FILE}"
echo "=========================================="
