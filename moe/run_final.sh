#!/bin/bash
# Final protocol on the six dev shapes: 10,000 steps, seeds 0/1/2, TEST metrics.
# Freeze the recipe on validation first; this script is meant to be run once per recipe.
# usage: moe/run_final.sh VARIANT [VARIANT ...]     Output: $SDF_RUNS/final
set -euo pipefail
export HERE="$(cd "$(dirname "$0")" && pwd)"
export RUNS="${SDF_RUNS:-$HERE/../results/runs}"
mkdir -p "$RUNS/final"
for v in "$@"; do for seed in 0 1 2; do for s in 69880 51808 400237 105414 1036318 96779; do
  out="$RUNS/final/${v}_${s}_s${seed}.json"
  [ -f "$out" ] || echo "$s $v $seed 10000 $out --test"
done; done; done | xargs -P "${JOBS:-2}" -L 1 bash -c 'python3 "$HERE/train_dev.py" "$0" "$1" "$2" "$3" "$4" "$5" >> "$RUNS/final/log.txt" 2>&1'
