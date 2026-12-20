#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/../backend"

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv is required. Install uv and ensure it is on PATH." >&2
    exit 1
fi

# Install missing dependencies without changing the checked-in lockfile.
uv sync --locked

# Keep Streamlit in the foreground so Ctrl+C stops the service cleanly.
exec uv run --locked python -m streamlit run imagegen/webui.py \
    --server.address "${STREAMLIT_SERVER_ADDRESS:-0.0.0.0}" \
    --server.port "${STREAMLIT_SERVER_PORT:-7861}" \
    --server.fileWatcherType none \
    "$@"
