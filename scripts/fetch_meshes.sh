#!/bin/bash
# Download the Thingi10K meshes used here (raw STL, dataset revision v1.5.0, about 17 MB in total)
# into data/raw_meshes/. Only these 18 files are fetched, not the 9 GB archive.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${SDF_DATA_ROOT:-$HERE/../data}/raw_meshes"
mkdir -p "$OUT"
DEV="69880 51808 400237 105414 1036318 96779"
HELDOUT="38290 70381 496670 96966 1313801 94675"
FRESH="416683 130030 472190 161093 1273630 136639"
for id in $DEV $HELDOUT $FRESH; do
  [ -f "$OUT/$id.stl" ] || curl -sSfL -o "$OUT/$id.stl" \
    "https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/v1.5.0/raw_meshes/$id.stl"
done
ls -l "$OUT"
