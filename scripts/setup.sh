#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PYTHON_CANDIDATE="${BUGBRAIN_PYTHON:-python3}"
if ! "$PYTHON_CANDIDATE" -c 'import sys; raise SystemExit(sys.version_info < (3, 11))'; then
  echo "Bug Brain Chess requires Python 3.11 or newer. Set BUGBRAIN_PYTHON to a compatible interpreter."
  exit 1
fi

if [[ ! -d .venv ]]; then
  "$PYTHON_CANDIDATE" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -e '.[dev,training]'
npm install
npm --prefix frontend install

if [[ "${1:-}" == "--with-data" ]]; then
  .venv/bin/python scripts/acquire_malecns.py
  .venv/bin/python scripts/prepare_malecns.py
fi

echo "Setup complete. Run: npm run dev"
