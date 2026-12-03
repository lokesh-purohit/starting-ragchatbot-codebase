#!/bin/bash
# Full quality gate: formatting + lint checks, then the offline test suite.
# Pass --fix to auto-format before checking.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ "${1:-}" = "--fix" ]; then
    ./scripts/format.sh
fi

./scripts/lint.sh
echo "==> pytest"
uv run pytest
echo "All quality checks passed."
