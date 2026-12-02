"""Extract one model's surface on one dev shape: marching cubes of its learned SDF.

Evaluates the checkpoint $SDF_RUNS/diag/<MODEL>_<SHAPE>.pt (from run_diag.sh: seed 0, 10k steps)
on a RES^3 grid over [-1, 1]^3, the team's extraction domain, and writes the zero level set to
$SDF_RUNS/recon/<MODEL>_<SHAPE>.ply plus grid facts and timing as JSON.
usage: python moe/reconstruct.py SHAPE MODEL [RES=192]
"""
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh
from skimage.measure import marching_cubes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import diag  # noqa: E402
import paths  # noqa: E402

OUT = paths.RUNS / "recon"


def main():
    shape, variant = sys.argv[1], sys.argv[2]
    res = int(sys.argv[3]) if len(sys.argv) > 3 else 192
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    model, _ = diag.load(variant, shape)
    lin = np.linspace(-1.0, 1.0, res, dtype=np.float32)
    plane = np.stack(np.meshgrid(lin, lin, indexing="ij"), -1).reshape(-1, 2)
    field = np.empty((res, res, res), dtype=np.float32)
    start = time.time()
    with torch.no_grad():
        for i in range(res):   # one x-slice at a time
            pts = np.column_stack([np.full(len(plane), lin[i], np.float32), plane])
            field[i] = torch.cat([model(b) for b in torch.from_numpy(pts).split(8192)]).numpy().reshape(res, res)
    eval_seconds = time.time() - start
    spacing = 2.0 / (res - 1)
    verts, faces, _, _ = marching_cubes(field, level=0.0, spacing=(spacing,) * 3)
    mesh = trimesh.Trimesh(verts - 1.0, faces, process=False)
    mesh.export(OUT / f"{variant}_{shape}.ply")
    info = {"shape": shape, "variant": variant, "resolution": res, "spacing": spacing,
            "vertices": len(mesh.vertices), "faces": len(mesh.faces), "eval_seconds": round(eval_seconds, 1),
            "field_min": float(field.min()), "field_max": float(field.max()),
            "touches_boundary": bool((np.abs(mesh.vertices) > 1 - 1.5 * spacing).any())}
    json.dump(info, open(OUT / f"{variant}_{shape}.json", "w"), indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
