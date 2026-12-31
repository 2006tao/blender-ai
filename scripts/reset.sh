#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[WorldForge] Resetting local project state in $ROOT/data ..."
"$ROOT/.venv/bin/python" -m server.reset
echo "[WorldForge] Reset complete."
