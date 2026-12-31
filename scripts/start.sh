#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ -f "$ROOT/.env" ]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

HOST="${WORLDFORGE_HOST:-127.0.0.1}"
PORT="${WORLDFORGE_PORT:-8765}"

if [ ! -d "$ROOT/web/dist" ] || [ "${WORLDFORGE_REBUILD_WEB:-0}" = "1" ]; then
  echo "[WorldForge] Building web frontend..."
  npm --prefix web run build
fi

echo "[WorldForge] Starting workbench at http://${HOST}:${PORT}"
exec "$ROOT/.venv/bin/uvicorn" server.app:app --host "$HOST" --port "$PORT"
