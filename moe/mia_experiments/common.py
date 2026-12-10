"""Paths and reporting shared by the local MoE experiments."""

import json
import sys

from moe.paths import BASELINE, DEV_DATA, ROOT

OUTPUTS = ROOT / "mia_outputs"
DEFAULT_MESH = "69880"
SEED = 0
COMPACT_COUNT = 2048


def use_reference():
    reference = BASELINE.resolve().parent
    if not (reference / "experiments" / "sparse_learned_router").is_dir():
        raise ImportError(f"Sparse-router checkout not found at {reference}")
    # Python must leave the reference checkout read-only even when importing.
    sys.dont_write_bytecode = True
    if str(reference) not in sys.path:
        sys.path.insert(0, str(reference))


def dataset_path(parser, mesh):
    path = DEV_DATA / f"{mesh}.npz"
    if not path.is_file():
        parser.error(f"Prepared mesh missing at {path}")
    return path


def write_report(name, report):
    OUTPUTS.mkdir(exist_ok=True)
    path = OUTPUTS / name
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report saved to {path}")
