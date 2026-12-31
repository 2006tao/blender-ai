#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[WorldForge] Installing Python environment in $ROOT/.venv ..."
if command -v uv >/dev/null 2>&1; then
  uv venv "$ROOT/.venv" --python 3.12 --allow-existing
  uv pip install --python "$ROOT/.venv/bin/python" -e ".[dev]"
else
  python3 -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/pip" install --upgrade pip
  "$ROOT/.venv/bin/pip" install -e ".[dev]"
fi

echo "[WorldForge] Installing Node dependencies..."
npm install
npm --prefix web install

echo "[WorldForge] Copying local Draco decoder to web/public/draco..."
mkdir -p "$ROOT/web/public/draco"
cp -f "$ROOT/web/node_modules/three/examples/jsm/libs/draco/gltf/"* "$ROOT/web/public/draco/"

echo "[WorldForge] Install complete."
