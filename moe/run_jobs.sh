#!/bin/bash
# Development runs on the six dev shapes: VALIDATION metrics only, skips runs already done.
# usage: moe/run_jobs.sh STEPS VARIANT:SEED [VARIANT:SEED ...]
#   e.g. moe/run_jobs.sh 3000 C6_K2048_c8:0 v5_K512_w103:0
# Runs $JOBS trainings in parallel (default 2). Output: $SDF_RUNS/dev (default results/runs/dev).
set -euo pipefail
export HERE="$(cd "$(dirname "$0")" && pwd)"
export RUNS="${SDF_RUNS:-$HERE/../results/runs}"
mkdir -p "$RUNS/dev"
STEPS=$1; shift
for vs in "$@"; do v=${vs%%:*}; seed=${vs##*:}
  for s in 69880 51808 400237 105414 1036318 96779; do
    out="$RUNS/dev/${v}_${s}_s${seed}_n${STEPS}.json"
    [ -f "$out" ] || echo "$s $v $seed $STEPS $out"
  done
done | xargs -P "${JOBS:-2}" -L 1 bash -c 'python3 "$HERE/train_dev.py" "$0" "$1" "$2" "$3" "$4" >> "$RUNS/dev/log.txt" 2>&1'
