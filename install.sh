#!/usr/bin/env bash
# Install Jarvis into a virtual environment in this folder and build the web UI.
set -euo pipefail

cd "$(dirname "$0")"

PYTHON=""
for candidate in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 &&
     "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
    PYTHON="$candidate"
    break
  fi
done
if [ -z "$PYTHON" ]; then
  echo "Jarvis needs Python 3.10 or newer." >&2
  exit 1
fi

echo "Using $($PYTHON --version)"
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e ".[all]"

if command -v npm >/dev/null 2>&1; then
  (cd web && npm install --silent && npm run build --silent)
else
  echo "npm was not found, so the web UI and the desktop window are not built. The terminal UI works."
fi

echo
echo "Done. Start with:"
echo "  source .venv/bin/activate"
echo "  jarvis providers    # see which models are ready"
echo "  jarvis              # terminal UI"
echo "  jarvis app          # desktop window"
