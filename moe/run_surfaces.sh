#!/bin/bash
# Surface pictures and metrics: extract each compared model's surface on the six dev shapes (marching
# cubes at 192^3), then compare it with the true mesh. Needs the checkpoints from
# `moe/run_diag.sh B0_wide B0_wide_cosine v5_K512_w103 C6_K2048_c8` and the meshes from fetch_meshes.sh.
# The compared models are MODELS in surface_eval.py.
# usage: moe/run_surfaces.sh [--dashboard DIR]
# Output: $SDF_RUNS/recon, $SDF_RUNS/surface, results/figures, results/surface_metrics.txt
set -euo pipefail
export HERE="$(cd "$(dirname "$0")" && pwd)"
export RUNS="${SDF_RUNS:-$HERE/../results/runs}"
mkdir -p "$RUNS/recon"
for v in B0_wide B0_wide_cosine v5_K512_w103 C6_K2048_c8; do for s in 69880 51808 400237 105414 1036318 96779; do
  [ -f "$RUNS/recon/${v}_${s}.json" ] || echo "$s $v"
done; done | xargs -P "${JOBS:-2}" -L 1 bash -c 'python3 "$HERE/reconstruct.py" "$0" "$1" 192 >> "$RUNS/recon/log.txt" 2>&1'
python3 "$HERE/surface_eval.py" "$@"
