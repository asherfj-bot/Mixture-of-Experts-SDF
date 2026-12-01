"""Build per-shape SDF datasets from raw Thingi10K meshes with the team baseline's exact settings.

Uses the team's sdf_baseline.data.prepare_mesh (exact triangle distances, data seed 2026) and the
SETTINGS of their scripts/prepare_thingi10k_dev_v1.py, so dev datasets match the ones the
baseline numbers came from. Run scripts/fetch_meshes.sh first.

usage: python scripts/prepare_datasets.py dev|heldout|ID [ID ...] [--jobs N]
  dev      the six development shapes        -> data/thingi10k_dev_v1/
  heldout  all twelve held-out candidates    -> data/heldout_v1/
  IDs      explicit file IDs                 -> data/heldout_v1/
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "moe"))
import paths  # noqa: E402

SETTINGS = {"seed": 2026, "n_train": 65536, "n_val": 8192, "n_test": 16384,
            "n_surface": 8192, "n_surface_eval": 4096, "distance_batch_size": 1024}


def prepare(job):
    file_id, out_dir = job
    paths.use_baseline()
    from sdf_baseline.data import prepare_mesh, save_dataset
    start = time.time()
    arrays, metadata = prepare_mesh(paths.RAW_MESHES / f"{file_id}.stl", **SETTINGS)
    save_dataset(out_dir / f"{file_id}.npz", arrays, metadata)
    v = metadata["mesh_validation"]
    return (f"{file_id}: faces={v['faces']} components={v['components']} "
            f"sha256={metadata['source_sha256'][:12]} {time.time() - start:.0f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("which", nargs="+", help="'dev', 'heldout', or Thingi10K file IDs")
    parser.add_argument("--jobs", type=int, default=2, help="meshes prepared in parallel")
    args = parser.parse_args()
    if args.which == ["dev"]:
        ids, out = paths.DEV_SHAPES, paths.DEV_DATA
    elif args.which == ["heldout"]:
        ids, out = paths.HELDOUT_SHAPES + paths.HELDOUT_FRESH, paths.HELDOUT_DATA
    else:
        ids, out = args.which, paths.HELDOUT_DATA
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        for line in pool.map(prepare, [(i, out) for i in ids]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
