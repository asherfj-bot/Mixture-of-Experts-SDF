#!/bin/bash
# Final protocol on held-out shapes never used during development: 10,000 steps, seeds 0/1/2, TEST metrics.
# usage: moe/run_heldout.sh VARIANT [VARIANT ...]     Output: $SDF_RUNS/heldout
# Shapes default to the six used so far; set SHAPES="..." to use another set
# (scripts/select_heldout.py lists a second, still unused set).
set -euo pipefail
export HERE="$(cd "$(dirname "$0")" && pwd)"
export RUNS="${SDF_RUNS:-$HERE/../results/runs}"
export SDF_DATA="${SDF_DATA_ROOT:-$HERE/../data}/heldout_v1"
SHAPES="${SHAPES:-38290 70381 496670 96966 1313801 94675}"
mkdir -p "$RUNS/heldout"
for v in "$@"; do for seed in 0 1 2; do for s in $SHAPES; do
  out="$RUNS/heldout/${v}_${s}_s${seed}.json"
  [ -f "$out" ] || echo "$s $v $seed 10000 $out --test"
done; done; done | xargs -P "${JOBS:-2}" -L 1 bash -c 'python3 "$HERE/train_dev.py" "$0" "$1" "$2" "$3" "$4" "$5" >> "$RUNS/heldout/log.txt" 2>&1'
