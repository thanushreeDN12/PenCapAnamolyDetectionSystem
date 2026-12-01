#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "Starting PenCap AI Defect Detector Backend (Linux)..."
WORKERS="${PENCAP_WORKERS:-2}"
HOST="${PENCAP_HOST:-0.0.0.0}"
PORT="${PENCAP_PORT:-8000}"

exec uvicorn main:app --host "$HOST" --port "$PORT" --workers "$WORKERS"
