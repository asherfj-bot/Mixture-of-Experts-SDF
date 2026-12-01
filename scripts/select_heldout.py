"""Pick held-out Thingi10K shapes that were never used during development.

Applies quality checks close to the team's development filters (closed, manifold, oriented,
one component, no degenerate/duplicate faces, no self/coplanar intersections, PWN, 500-30,000
faces), excludes the six development shapes and their Things, then ranks candidates by
SHA256("thingi10k-heldout-v1:" + file_id) within each face-count band, as the team's rule does
with its own salt. Four per band, distinct Things: the first two per band form the held-out set
already used (paths.HELDOUT_SHAPES), the next two the fresh set (paths.HELDOUT_FRESH).

usage: python scripts/select_heldout.py [--metadata DIR]   (downloads the two CSVs if missing)
"""
import argparse
import csv
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "moe"))
import paths  # noqa: E402

URL = "https://huggingface.co/datasets/Thingi10K/Thingi10K/resolve/v1.5.0/metadata/{}"
DEV_THINGS = {"22803", "15644", "213343", "36554", "644933", "33509"}
BANDS = [(500, 2000), (2001, 10000), (10001, 30000)]


def passes(g, s):
    faces = int(g["num_faces"])
    return (int(g["num_boundary_edges"]) == 0 and g["vertex_manifold"] == "1" and g["edge_manifold"] == "1"
            and g["oriented"] == "1" and int(g["num_connected_components"]) == 1
            and int(g["num_geometrical_degenerated_faces"]) == 0
            and int(g["num_combinatorial_degenerated_faces"]) == 0 and int(g["num_duplicated_faces"]) == 0
            and int(g["num_self_intersections"]) == 0 and int(g["num_coplanar_intersecting_faces"]) == 0
            and s.get("PWN") == "TRUE" and float(g["total_area"]) > 0 and 500 <= faces <= 30000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", default=str(paths.DATA_ROOT / "metadata"))
    meta = Path(parser.parse_args().metadata)
    meta.mkdir(parents=True, exist_ok=True)
    for name in ("geometry_data.csv", "input_summary.csv"):
        if not (meta / name).exists():
            urllib.request.urlretrieve(URL.format(name), meta / name)
    geometry = {r["file_id"]: r for r in csv.DictReader(open(meta / "geometry_data.csv"))}
    summary = {r["ID"]: r for r in csv.DictReader(open(meta / "input_summary.csv"))}
    eligible = [(fid, int(g["num_faces"]), summary[fid]["Thing ID"]) for fid, g in geometry.items()
                if fid in summary and passes(g, summary[fid])]
    print(f"eligible meshes: {len(eligible)}")
    used, picks = set(DEV_THINGS), []
    for lo, hi in BANDS:
        ranked = sorted((e for e in eligible if lo <= e[1] <= hi and e[0] not in paths.DEV_SHAPES),
                        key=lambda e: hashlib.sha256(f"thingi10k-heldout-v1:{e[0]}".encode()).hexdigest())
        band = []
        for fid, faces, thing in ranked:
            if thing not in used:
                band.append((fid, faces))
                used.add(thing)
            if len(band) == 4:
                break
        picks.append(band)
        print(f"{lo}-{hi} faces: " + ", ".join(f"{f} ({n})" for f, n in band))
    first = [f for band in picks for f, _ in band[:2]]
    second = [f for band in picks for f, _ in band[2:]]
    print("held-out set (used):", " ".join(first), "| matches paths.py:", first == paths.HELDOUT_SHAPES)
    print("fresh set (unused): ", " ".join(second), "| matches paths.py:", second == paths.HELDOUT_FRESH)


if __name__ == "__main__":
    main()
