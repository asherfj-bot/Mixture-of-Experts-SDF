#!/bin/bash
# Full-budget runs with checkpoints for diag.py: dev shapes, seed 0, 10,000 steps, saved weights.
# Validation metrics only unless --test is given.
# usage: moe/run_diag.sh [--test] VARIANT [VARIANT ...]     Output: $SDF_RUNS/diag
set -euo pipefail
export HERE="$(cd "$(dirname "$0")" && pwd)"
export RUNS="${SDF_RUNS:-$HERE/../results/runs}"
TEST=""; if [ "${1:-}" = "--test" ]; then TEST="--test"; shift; fi
mkdir -p "$RUNS/diag"
for v in "$@"; do for s in 69880 51808 400237 105414 1036318 96779; do
  out="$RUNS/diag/${v}_${s}.json"
  [ -f "$out" ] || echo "$s $v 0 10000 $out --save $RUNS/diag/${v}_${s}.pt $TEST"
done; done | xargs -P "${JOBS:-2}" -L 1 bash -c 'python3 "$HERE/train_dev.py" "$@" >> "$RUNS/diag/log.txt" 2>&1' _
