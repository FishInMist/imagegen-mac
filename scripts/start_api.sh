#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../backend"

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv is required. Install uv and ensure it is on PATH." >&2
    exit 1
fi

exec uv run --locked python -m imagegen._api_service start
