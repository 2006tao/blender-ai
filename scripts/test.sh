#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[WorldForge] 1/3 Building web frontend..."
npm --prefix web run build

echo "[WorldForge] 2/3 Running Python test suite..."
WORLDFORGE_DATA_DIR="${WORLDFORGE_DATA_DIR:-$ROOT/.supervision/iteration2/devdata}" "$ROOT/.venv/bin/pytest" -v

echo "[WorldForge] 3/3 Running browser E2E suite..."
if [ -f "$ROOT/tests/e2e/run_e2e.mjs" ]; then
  node "$ROOT/tests/e2e/run_e2e.mjs"
else
  echo "[WorldForge] E2E script not yet present, skipping."
fi
