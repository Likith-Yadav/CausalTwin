#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY_BIN="${SCRIPT_DIR}/.venv/bin/python"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="$(command -v python3 || command -v python)"
fi
exec "$PY_BIN" "${SCRIPT_DIR}/start.py" "$@"
