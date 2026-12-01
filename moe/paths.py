"""Where things live. Every location can be overridden with an environment variable.

SDF_BASELINE   folder that contains the team's `sdf_baseline` package
               (default: ../sdf-mixture-of-experts/baseline, i.e. the team repo cloned next to this one)
SDF_DATA_ROOT  folder with the prepared datasets            (default: <this repo>/data)
SDF_RUNS       folder for run outputs (one JSON per run)    (default: <this repo>/results/runs)
SDF_DATA       dataset folder used by train_dev.py          (default: <SDF_DATA_ROOT>/thingi10k_dev_v1)
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path(os.environ.get("SDF_BASELINE", ROOT.parent / "sdf-mixture-of-experts" / "baseline"))
DATA_ROOT = Path(os.environ.get("SDF_DATA_ROOT", ROOT / "data"))
DEV_DATA = DATA_ROOT / "thingi10k_dev_v1"
HELDOUT_DATA = DATA_ROOT / "heldout_v1"
RAW_MESHES = DATA_ROOT / "raw_meshes"
RUNS = Path(os.environ.get("SDF_RUNS", ROOT / "results" / "runs"))
TEAM_RESULTS = BASELINE / "results"

DEV_SHAPES = ["69880", "51808", "400237", "105414", "1036318", "96779"]
# scripts/select_heldout.py picks 12 unseen candidates (4 per size band). The first 6 were used to
# test the current recipe; the other 6 have never been used and are reserved for the next test.
HELDOUT_SHAPES = ["38290", "70381", "496670", "96966", "1313801", "94675"]
HELDOUT_FRESH = ["416683", "130030", "472190", "161093", "1273630", "136639"]


def use_baseline():
    """Make the team's `sdf_baseline` package importable (data loading, FPS, B0/B1 models)."""
    if not (BASELINE / "sdf_baseline").is_dir():
        raise ImportError(f"sdf_baseline not found in {BASELINE}. Clone the team repo next to this one "
                          "or set SDF_BASELINE to its baseline/ folder.")
    if str(BASELINE) not in sys.path:
        sys.path.insert(0, str(BASELINE))
