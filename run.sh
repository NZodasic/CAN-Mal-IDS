#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

clean_project_pycache() {
    find . -path "./.venv" -prune -o -type d -name "__pycache__" -prune -exec rm -rf {} +
    find . -path "./.venv" -prune -o -type f -name "*.pyc" -exec rm -f {} +
}

export PYTHONDONTWRITEBYTECODE=1
clean_project_pycache
trap clean_project_pycache EXIT

if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="${PYTHON:-python3}"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="${PYTHON:-python}"
else
    echo "Python is not installed or not available in PATH." >&2
    exit 1
fi

if [ ! -d ".venv" ]; then
    "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install --no-compile -r requirements.txt

export PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}"

if [ "$#" -eq 0 ]; then
    set -- --dry-run
fi

python -B main.py "$@"
