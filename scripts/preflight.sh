#!/bin/bash
# Must pass before every training run (CLAUDE.md hard rule 2). Extra flags go to preflight.py,
# e.g. `bash scripts/preflight.sh --minutes 240`.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
exec "$PY" scripts/preflight.py "$@"
