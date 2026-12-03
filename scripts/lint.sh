#!/bin/bash
# Check formatting and lint without modifying files. Non-zero exit on any problem.
set -uo pipefail
cd "$(dirname "$0")/.."

status=0
echo "==> isort (check)"
uv run isort --check-only --diff . || status=1
echo "==> black (check)"
uv run black --check --diff . || status=1
echo "==> flake8"
uv run flake8 . || status=1

if [ "$status" -ne 0 ]; then
    echo "Quality checks failed. Run ./scripts/format.sh to fix formatting."
fi
exit "$status"
