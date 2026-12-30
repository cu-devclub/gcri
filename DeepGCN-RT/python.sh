#!/bin/bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${GCRI_PYTHON:-python}"

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/src/gcri:$ROOT/src/gcri_mtl:$ROOT/src/upstream${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON_BIN" "$@"
