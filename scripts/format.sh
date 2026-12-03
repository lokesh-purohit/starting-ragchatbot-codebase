#!/bin/bash
# Auto-format the codebase in place: sort imports (isort), then format (black).
set -euo pipefail
cd "$(dirname "$0")/.."

echo "==> isort"
uv run isort .
echo "==> black"
uv run black .
