"""Compare each model's generated surface with the true surface it was trained on.

Needs the true meshes (scripts/fetch_meshes.sh), the dev datasets (for each shape's normalisation)
and the surfaces extracted by reconstruct.py. For each dev shape and model:

  chamfer_l1          mean of the two directed distances between the surfaces: 20,000 area-uniform
                      samples on each, measured to the other *continuous* surface (no sampling floor)
  fscore_01, _005     harmonic mean of precision (share of generated samples within t of the true
                      surface) and recall (share of true samples within t of the generated one)
  normal_consistency  mean |n . n'| between a sample's face normal and that of its closest face
  hd95                95th percentile of the larger directed distance
  mmd2                unbiased squared maximum mean discrepancy between 8,192 generated and 8,192 true
                      surface samples (Gaussian kernel, sigma = 0.02), averaged over 3 independent draws.
                      It is centred on 0 for a perfect surface. mmd2_band is two standard deviations of
                      that average when both samples come from the true surface (from 8 true-vs-true
                      draws): values inside +-mmd2_band are at the sampling-noise level.

Writes $SDF_RUNS/surface/metrics.json, results/surface_metrics.txt and results/figures/*.png.
usage: python moe/surface_eval.py [--reuse-metrics] [--no-figures] [--dashboard DIR] [--model-figures MODEL_ID DIR]
  --reuse-metrics   read the metrics from $SDF_RUNS/surface/metrics.json instead of recomputing them
  --no-figures      skip the per-shape surface pictures
  --dashboard DIR   also write the dashboard's data files to DIR
  --model-figures MODEL_ID DIR
                    also draw one model's pictures for its page (true vs that model on each shape, and an
                    overview of all six) into DIR, relative to the repo; MODEL_ID is mlp, mlp_cos, current or c6
"""
import json
import os
import sys
import textwrap
from datetime import datetime, timezone

import matplotlib
import numpy as np
import point_cloud_utils as pcu
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402

paths.use_baseline()
from sdf_baseline.data import load_dataset  # noqa: E402

MODELS = [("B0_wide", "mlp", "MLP, 74k params"), ("B0_wide_cosine", "mlp_cos", "MLP, 74k params, cosine LR"),
          ("v5_K512_w103", "current", "Current model"), ("C6_K2048_c8", "c6", "C6 (recommended)")]
OWNER = {"mlp": "the MLP", "mlp_cos": "the cosine-LR MLP", "current": "the current model", "c6": "C6"}
SHORT = {"69880": "FIBIAC computer", "51808": "MotorBoat V8", "400237": "Noisemaker",
         "105414": "Advent calendar", "1036318": "Toyota 22RE engine", "96779": "Rocket engine"}
N_EVAL, N_MMD, SIGMA, TAUS = 20000, 8192, 0.02, (0.01, 0.005)
N_DRAWS, N_FLOOR = 3, 8                                              # MMD draws per model, true-vs-true draws per shape
N_DASH, ERR_CAP = 4096, 0.005                                       # ERR_CAP matches the dashboard's colour scale
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]                 # categorical slots 1-4
RAMP = LinearSegmentedColormap.from_list("err", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
INK, INK2, GRID, TRUE_GREY = "#191919", "#666666", "#e7e7e7", "#c9c9c9"
RECON, OUT, FIG = paths.RUNS / "recon", paths.RUNS / "surface", paths.ROOT / "results" / "figures"
LIGHT = np.array([-0.45, -1.0, 0.65]) / np.linalg.norm([-0.45, -1.0, 0.65])   # (right, depth, up)


def true_mesh(shape):
    _, meta = load_dataset(paths.DEV_DATA / f"{shape}.npz")
    norm = meta["normalization"]
    raw = trimesh.load(paths.RAW_MESHES / f"{shape}.stl", process=False)
    verts = (np.asarray(raw.vertices) - np.asarray(norm["center"])) * norm["scale"]
    return trimesh.Trimesh(verts, raw.faces, process=False)


def sample(mesh, n, seed):
    """Area-uniform points with the normal of the face each lies on."""
    rng = np.random.default_rng(seed)
    areas = np.asarray(mesh.area_faces)
    fid = rng.choice(len(areas), size=n, p=areas / areas.sum())
    uv = rng.random((n, 2))
    flip = uv.sum(1) > 1
    uv[flip] = 1 - uv[flip]
    tri = np.asarray(mesh.triangles)[fid]
    pts = tri[:, 0] + uv[:, :1] * (tri[:, 1] - tri[:, 0]) + uv[:, 1:] * (tri[:, 2] - tri[:, 0])
    return pts, np.asarray(mesh.face_normals)[fid]


def distance_to(points, mesh):
    d, fid, _ = pcu.closest_points_on_mesh(np.ascontiguousarray(points, np.float64),
                                            np.ascontiguousarray(mesh.vertices, np.float64),
                                            np.ascontiguousarray(mesh.faces, np.int64))
    return np.abs(d), fid


def mmd2(x, y, sigma=SIGMA, block=2048):
    """Unbiased squared MMD between two point sets, Gaussian kernel."""
    x, y = x.astype(np.float32), y.astype(np.float32)

    def ksum(a, b, same):
        total = 0.0
        for i in range(0, len(a), block):
            ai = a[i:i + block]
            d2 = np.maximum((ai ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * ai @ b.T, 0)
            total += np.exp(-d2 / (2 * sigma ** 2)).sum(dtype=np.float64)
        return total - (len(a) if same else 0)      # drop k(x_i, x_i) = 1 on the diagonal
    m, n = len(x), len(y)
    return ksum(x, x, True) / (m * (m - 1)) + ksum(y, y, True) / (n * (n - 1)) - 2 * ksum(x, y, False) / (m * n)


def mmd2_mean(a, b, seed):
    """mmd2 between N_MMD samples of each mesh, averaged over N_DRAWS independent draws."""
    return np.mean([mmd2(sample(a, N_MMD, seed + 2 * k)[0], sample(b, N_MMD, seed + 2 * k + 1)[0])
                    for k in range(N_DRAWS)])


def mmd2_band(true):
    """Two standard deviations of mmd2_mean when both samples come from the true surface.

    The unbiased estimate is centred on 0 for a perfect surface, so a value inside +-band
    can't be told apart from a second sample of the true surface."""
    single = [mmd2(sample(true, N_MMD, 100 + 2 * k)[0], sample(true, N_MMD, 101 + 2 * k)[0]) for k in range(N_FLOOR)]
    return 2 * np.std(single, ddof=1) / np.sqrt(N_DRAWS)


def metrics(true, gen):
    pg, ng = sample(gen, N_EVAL, seed=1)
    pt, nt = sample(true, N_EVAL, seed=2)
    d_gt, f_gt = distance_to(pg, true)          # generated -> true: precision side
    d_tg, f_tg = distance_to(pt, gen)           # true -> generated: recall side
    row = {"chamfer_l1": 0.5 * (d_gt.mean() + d_tg.mean()),
           "normal_consistency": 0.5 * (np.abs((ng * np.asarray(true.face_normals)[f_gt]).sum(1)).mean()
                                        + np.abs((nt * np.asarray(gen.face_normals)[f_tg]).sum(1)).mean()),
           "hd95": max(np.quantile(d_gt, 0.95), np.quantile(d_tg, 0.95)),
           "mmd2": mmd2_mean(gen, true, seed=40)}
    for t in TAUS:
        p, r = (d_gt <= t).mean(), (d_tg <= t).mean()
        row["fscore_" + str(t).split(".")[1]] = 2 * p * r / (p + r) if p + r else 0.0
    return {k: float(v) for k, v in row.items()}


def view_matrix(yaw=-0.65, pitch=0.35):
    """Rows give (right, depth away from the viewer, up): the dashboard's 3D view."""
    cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
    return np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])


def n_render(mesh):
    """Enough samples that the splats cover the visible surface without holes."""
    return int(np.clip(mesh.area * 120_000, 400_000, 1_400_000))


def view_fit(points, long_side=480, margin=0.05, square=False):
    """Image size and screen transform that fit the shape's projection in the dashboard's view."""
    M = view_matrix()
    v = points @ M.T
    lo, hi = v[:, [0, 2]].min(0), v[:, [0, 2]].max(0)
    ext = hi - lo
    if square:                                             # same-size cells for a grid of shapes
        return {"M": M, "s": (1 - 2 * margin) * long_side / ext.max(), "c": (lo + hi) / 2,
                "W": long_side, "H": long_side, "tall": False}
    aspect = ext[1] / ext[0]
    tall = aspect > 1.6                                    # tall: portrait panels in one row
    if tall:
        aspect = min(aspect, 2.6)
        W, H = int(round(long_side / aspect)), long_side
    else:
        aspect = float(np.clip(aspect, 0.42, 1.15))
        W, H = long_side, int(round(long_side * aspect))
    s = min((1 - 2 * margin) * W / ext[0], (1 - 2 * margin) * H / ext[1])
    return {"M": M, "s": s, "c": (lo + hi) / 2, "W": W, "H": H, "tall": tall}


def render(pts, normals, rgb, view):
    """Depth-buffered 2x2 splats of dense surface samples, lit from the viewer's upper left."""
    W, H, s = view["W"], view["H"], view["s"]
    v, nv = pts @ view["M"].T, normals @ view["M"].T
    px = np.round(W / 2 + s * (v[:, 0] - view["c"][0])).astype(int)
    py = np.round(H / 2 - s * (v[:, 2] - view["c"][1])).astype(int)
    col = np.clip(rgb * (0.32 + 0.68 * np.abs(nv @ LIGHT))[:, None], 0, 1)
    X = np.concatenate([px, px + 1, px, px + 1])
    Y = np.concatenate([py, py, py + 1, py + 1])
    D, C = np.tile(v[:, 1], 4), np.tile(col, (4, 1))
    ok = (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
    pid, D, C = Y[ok] * W + X[ok], D[ok], C[ok]
    order = np.lexsort((D, pid))                         # per pixel, nearest sample first
    upid, first = np.unique(pid[order], return_index=True)
    img = np.ones((W * H, 3))
    img[upid] = C[order[first]]
    return img.reshape(H, W, 3)


def shape_figure(shape, true, gens, rows):
    """The true surface, then each model's surface coloured by its distance to the true one.

    Two rows of three panels, or one row of six for a tall shape; the last panel is the colour key."""
    n = n_render(true)
    pts, nrm = sample(true, n, seed=7)
    view = view_fit(pts)
    tall = view["tall"]
    wrap = (lambda t: textwrap.fill(t, 19)) if tall else (lambda t: t)  # noqa: E731
    sep = "\n" if tall else "  ·  "
    panels = [(wrap("True surface (training target)"), render(pts, nrm, np.tile(to_rgb(TRUE_GREY), (n, 1)), view),
               wrap(f"{len(true.faces):,} faces in the original mesh"))]
    for (variant, mid, label), gen in zip(MODELS, gens):
        pts, nrm = sample(gen, n, seed=7)
        d, _ = distance_to(pts, true)
        r = rows[mid]
        panels.append((wrap(label), render(pts, nrm, RAMP(np.clip(d / ERR_CAP, 0, 1))[:, :3], view),
                       f"Chamfer {r['chamfer_l1']:.4f}{sep}F-score {r['fscore_01']:.3f}"))
    ncol, nrow, pw = (6, 1, 1.75) if tall else (3, 2, 3.2)
    ph = pw * view["H"] / view["W"]
    title_h, note_h, top = (0.44, 0.44, 0.45) if tall else (0.28, 0.3, 0.45)
    foot = 0.0 if tall else 0.62                      # wide layouts put the explanation in a footer
    fw, fh = ncol * pw + 0.1, top + nrow * (title_h + ph + note_h) + foot
    fig = plt.figure(figsize=(fw, fh), dpi=110)
    cells = []
    for idx in range(nrow * ncol):
        r, c = divmod(idx, ncol)
        y0 = fh - top - r * (title_h + ph + note_h) - title_h - ph
        cells.append(fig.add_axes([(0.05 + c * pw) / fw, y0 / fh, pw / fw, ph / fh]))
    for ax, (title, img, note) in zip(cells, panels):
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, color=INK, pad=3, linespacing=1.2)
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color=INK2,
                linespacing=1.3)
    key = cells[-1]
    key.set_axis_off()
    explain = ("Each model's surface is its zero level set, extracted with marching cubes at 192³. "
               "Chamfer: mean distance between the two surfaces (lower is better). F-score: share of both "
               "surfaces within 0.01 of the other (higher is better). Shapes are scaled so their longest side is 1.6.")
    norm = plt.cm.ScalarMappable(cmap=RAMP, norm=plt.Normalize(0, ERR_CAP))
    ticks, labels = [0, ERR_CAP / 2, ERR_CAP], ["0", f"{ERR_CAP / 2:g}", f"{ERR_CAP:g} or more"]
    if tall:
        key.text(0.08, 1.0, "Distance to\nthe true surface", transform=key.transAxes, fontsize=9.5, color=INK, va="bottom")
        cax = key.inset_axes([0.08, 0.6, 0.1, 0.36])
        bar = fig.colorbar(norm, cax=cax, orientation="vertical")
        key.text(0.08, 0.53, textwrap.fill(explain, 22), transform=key.transAxes, fontsize=8, color=INK2, va="top",
                 linespacing=1.4)
    else:
        key.text(0.06, 0.72, "Distance to the true surface", transform=key.transAxes, fontsize=9.5, color=INK,
                 va="bottom")
        cax = key.inset_axes([0.06, 0.5, 0.66, 0.12])
        bar = fig.colorbar(norm, cax=cax, orientation="horizontal")
        fig.text(0.05 / fw, (foot - 0.08) / fh, textwrap.fill(explain, 150), fontsize=8.5, color=INK2, va="top",
                 linespacing=1.4)
    bar.set_ticks(ticks)
    bar.set_ticklabels(labels)
    bar.ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    bar.outline.set_visible(False)
    fig.text(0.05 / fw, 1 - 0.12 / fh, f"{SHORT[shape]} (file {shape}): the true surface and each model's generated surface",
             fontsize=11.5, color=INK, va="top")
    fig.savefig(FIG / f"surfaces_{shape}.png", facecolor="white")
    plt.close(fig)


EXPLAIN_ONE = ("The coloured surface is where the model's predicted distance is 0, extracted with marching cubes "
               "at 192³. Chamfer: mean distance between the two surfaces (lower is better). F-score: share of both "
               "surfaces within 0.01 of the other (higher is better). Shapes are scaled so their longest side is 1.6.")


def colour_key(fig, fw, fh, y_top, text):
    """The distance colour bar and an explanation below it, starting y_top inches above the bottom.

    Returns the height in inches that it needs."""
    fig.text(0.05 / fw, y_top / fh, "Distance to the true surface", fontsize=9.5, color=INK, va="top")
    cax = fig.add_axes([0.05 / fw, (y_top - 0.42) / fh, min(2.6, fw - 0.3) / fw, 0.13 / fh])
    bar = fig.colorbar(plt.cm.ScalarMappable(cmap=RAMP, norm=plt.Normalize(0, ERR_CAP)), cax=cax,
                       orientation="horizontal")
    bar.set_ticks([0, ERR_CAP / 2, ERR_CAP])
    bar.set_ticklabels(["0", f"{ERR_CAP / 2:g}", f"{ERR_CAP:g} or more"])
    bar.ax.tick_params(labelsize=8.5, colors=INK2, length=0)
    bar.outline.set_visible(False)
    fig.text(0.05 / fw, (y_top - 0.78) / fh, text, fontsize=8.5, color=INK2, va="top", linespacing=1.4)


def key_height(fw, text):
    wrapped = textwrap.fill(text, int(fw * 15.5))
    return wrapped, 1.0 + 0.2 * (wrapped.count("\n") + 1)


def single_figure(shape, true, gen, row, mid, label, out_dir):
    """The true surface beside one model's surface, coloured by its distance to the true one.

    Returns that model's surface rendered in a square cell, for the overview."""
    n = min(int(1.6 * n_render(true)), 2_000_000)      # denser: these panels are shown larger
    tp, tn = sample(true, n, seed=7)
    gp, gn = sample(gen, n, seed=7)
    d, _ = distance_to(gp, true)
    rgb = RAMP(np.clip(d / ERR_CAP, 0, 1))[:, :3]
    view = view_fit(tp)
    view = view_fit(tp, long_side=900 if view["tall"] else 560)   # these panels are shown larger
    imgs = [render(tp, tn, np.tile(to_rgb(TRUE_GREY), (n, 1)), view), render(gp, gn, rgb, view)]
    pw = 2.4 if view["tall"] else 3.6
    ph = pw * view["H"] / view["W"]
    fw = 2 * pw + 0.1
    text, foot = key_height(fw, EXPLAIN_ONE)
    top, title_h, note_h = 0.45, 0.3, 0.32
    fh = top + title_h + ph + note_h + foot
    fig = plt.figure(figsize=(fw, fh), dpi=110)
    titles = ["True surface (training target)", label]
    notes = [f"{len(true.faces):,} faces in the original mesh",
             f"Chamfer {row['chamfer_l1']:.4f}  ·  F-score {row['fscore_01']:.3f}"]
    for c, (img, title, note) in enumerate(zip(imgs, titles, notes)):
        ax = fig.add_axes([(0.05 + c * pw) / fw, (foot + note_h) / fh, pw / fw, ph / fh])
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(title, fontsize=10, color=INK, pad=3)
        ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color=INK2)
    colour_key(fig, fw, fh, foot - 0.08, text)
    fig.text(0.05 / fw, 1 - 0.12 / fh, f"{SHORT[shape]}: the true surface and {OWNER[mid]}'s surface",
             fontsize=11.5, color=INK, va="top")
    fig.savefig(out_dir / f"surfaces_{shape}.png", facecolor="white")
    plt.close(fig)
    return render(gp, gn, rgb, view_fit(tp, square=True))


def overview_figure(mid, cells, rows, out_dir):
    """One model's surfaces on every shape, in a 2 x 3 grid of square cells."""
    pw = ph = 2.9
    fw = 3 * pw + 0.1
    text, foot = key_height(fw, EXPLAIN_ONE)
    top, title_h, note_h = 0.45, 0.3, 0.32
    fh = top + 2 * (title_h + ph + note_h) + foot
    fig = plt.figure(figsize=(fw, fh), dpi=110)
    for i, (shape, img) in enumerate(cells.items()):
        r, c = divmod(i, 3)
        y0 = fh - top - r * (title_h + ph + note_h) - title_h - ph
        ax = fig.add_axes([(0.05 + c * pw) / fw, y0 / fh, pw / fw, ph / fh])
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(SHORT[shape], fontsize=10, color=INK, pad=3)
        ax.text(0.5, -0.02, f"Chamfer {rows[shape]['chamfer_l1']:.4f}  ·  F-score {rows[shape]['fscore_01']:.3f}",
                transform=ax.transAxes, ha="center", va="top", fontsize=8.5, color=INK2)
    colour_key(fig, fw, fh, foot - 0.08, text)
    name = OWNER[mid][0].upper() + OWNER[mid][1:]
    fig.text(0.05 / fw, 1 - 0.12 / fh, f"{name}'s generated surface on each of the six development shapes",
             fontsize=11.5, color=INK, va="top")
    fig.savefig(out_dir / "overview.png", facecolor="white")
    plt.close(fig)


def metric_chart(table):
    specs = [("chamfer_l1", "Chamfer distance between the surfaces (lower is better)", 1),
             ("fscore_01", "F-score at 0.01: share of both surfaces within 0.01 of the other (higher is better)", 1),
             ("mmd2", "MMD² ×10⁻⁴ (lower is better; shaded: sampling noise, where a perfect surface would land)", 1e4)]
    shapes = list(SHORT)
    fig, axes = plt.subplots(len(specs), 1, figsize=(8.2, 3.0 * len(specs) + 0.6), dpi=110)
    bar_h = 0.16
    for ax, (field, title, scale) in zip(axes, specs):
        for i, (variant, mid, label) in enumerate(MODELS):
            ys = [k + (i - 1.5) * (bar_h + 0.05) for k in range(len(shapes))]
            vals = [table[(s, mid)][field] * scale for s in shapes]
            if field == "fscore_01":   # values crowd near 1, so dots on a cropped axis instead of bars from 0
                ax.scatter(vals, ys, s=44, color=COLORS[i], edgecolors="white", linewidths=1.2, label=label, zorder=3)
            else:
                ax.barh(ys, vals, height=bar_h, color=COLORS[i], label=label, zorder=2)
        if field == "fscore_01":
            lo = min(table[(s, mid)][field] for s in shapes for _, mid, _ in MODELS)
            ax.set_xlim(np.floor(lo * 50) / 50, 1.002)
            for k in range(len(shapes)):
                ax.plot([0, 1.002], [k, k], color=GRID, lw=1, zorder=1)
        if field == "mmd2":
            for k, s in enumerate(shapes):
                b = table[(s, "c6")]["mmd2_band"] * scale
                ax.fill_betweenx([k - 0.45, k + 0.45], -b, b, color="#8a8a8a", alpha=0.18, lw=0, zorder=1)
        ax.set_yticks(range(len(shapes)))
        ax.set_yticklabels([SHORT[s] for s in shapes], fontsize=9, color=INK)
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.grid(axis="x", color=GRID, lw=1, zorder=0)
        ax.tick_params(axis="x", labelsize=8.5, colors=INK2, length=0)
        ax.tick_params(axis="y", length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if field != "fscore_01":
            ax.axvline(0, color="#c2c2c2", lw=1, zorder=1)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.01, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(FIG / "surface_metrics.png", facecolor="white")
    plt.close(fig)


def dashboard_files(out_dir, table, gen_points, shapes):
    code = open(os.path.abspath(__file__)).read()
    meta = lambda inputs: [{"label": "surface_eval.py", "value": code, "type": "code", "lang": "python"},  # noqa: E731
                           {"label": "Input", "value": inputs},
                           {"label": "Generated", "value": datetime.now(timezone.utc).isoformat(timespec="seconds")}]
    rows = []
    for s in shapes:
        for variant, mid, label in MODELS:
            r = table[(s, mid)]
            rows.append({"key": f"{s}:{mid}", "shape": s, "shape_name": SHORT[s], "model_id": mid, "model": label,
                         "chamfer_l1": round(r["chamfer_l1"], 7), "fscore_01": round(r["fscore_01"], 5),
                         "fscore_005": round(r["fscore_005"], 5), "normal_consistency": round(r["normal_consistency"], 5),
                         "hd95": round(r["hd95"], 6), "mmd2_e4": round(r["mmd2"] * 1e4, 5),
                         "mmd2_band_e4": round(r["mmd2_band"] * 1e4, 5)})
    with open(os.path.join(out_dir, "surface_metrics.json"), "w") as fh:
        json.dump({"rows": rows, "meta": meta("True meshes, and surfaces extracted from each model at 192^3 "
                                               "(runs/recon/<model>_<shape>.ply)")}, fh, separators=(",", ":"))
    with open(os.path.join(out_dir, "generated_points.json"), "w") as fh:
        json.dump({"rows": gen_points, "meta": meta("Surfaces extracted from each model at 192^3 and the true meshes")},
                  fh, separators=(",", ":"))


def dash_points(shape, mid, true, gen):
    """N_DASH points on a generated surface with their distance to the true surface, for the dashboard."""
    pts, _ = sample(gen, N_DASH, seed=5)
    d, _ = distance_to(pts, true)
    return [{"shape": shape, "model_id": mid, "x": round(float(p[0]), 3), "y": round(float(p[1]), 3),
             "z": round(float(p[2]), 3), "err": round(float(e), 4)} for p, e in zip(pts, d)]


def main():
    dash_dir = sys.argv[sys.argv.index("--dashboard") + 1] if "--dashboard" in sys.argv else None
    reuse, figures = "--reuse-metrics" in sys.argv, "--no-figures" not in sys.argv
    one = None                                      # --model-figures MODEL_ID DIR: pictures for one model's page
    if "--model-figures" in sys.argv:
        i = sys.argv.index("--model-figures")
        one = (sys.argv[i + 1], paths.ROOT / sys.argv[i + 2], {})
        one[1].mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    shapes, table, gen_points = paths.DEV_SHAPES, {}, []
    if reuse:
        table = {(r["shape"], r["model_id"]): {k: v for k, v in r.items() if k not in ("shape", "model_id")}
                 for r in json.load(open(OUT / "metrics.json"))}
    for s in shapes:
        if reuse and not figures and not dash_dir and not one:
            break                                   # chart and table only: no meshes needed
        true = true_mesh(s)
        gens = [trimesh.load(RECON / f"{variant}_{s}.ply", process=False) for variant, _, _ in MODELS]
        if not reuse:
            band = mmd2_band(true)
            for (variant, mid, label), gen in zip(MODELS, gens):
                table[(s, mid)] = {**metrics(true, gen), "mmd2_band": float(band)}
                print(s, mid, {k: round(v, 5) for k, v in table[(s, mid)].items()}, flush=True)
        if dash_dir:
            gen_points += [p for (_, mid, _), gen in zip(MODELS, gens) for p in dash_points(s, mid, true, gen)]
        if figures:
            shape_figure(s, true, gens, {mid: table[(s, mid)] for _, mid, _ in MODELS})
        if one:
            k = [mid for _, mid, _ in MODELS].index(one[0])
            one[2][s] = single_figure(s, true, gens[k], table[(s, one[0])], one[0], MODELS[k][2], one[1])
    if not reuse:
        json.dump([{"shape": s, "model_id": mid, **table[(s, mid)]} for s in shapes for _, mid, _ in MODELS],
                  open(OUT / "metrics.json", "w"), indent=1)
    if one:
        overview_figure(one[0], one[2], {s: table[(s, one[0])] for s in shapes}, one[1])
    metric_chart(table)
    write_table(table, shapes)
    if dash_dir:
        dashboard_files(dash_dir, table, gen_points, shapes)


def write_table(table, shapes):
    head = (f"{'shape':29s} {'model':27s} {'chamfer':>8s} {'F@0.01':>7s} {'F@0.005':>8s} {'normals':>8s} "
            f"{'HD95':>7s} {'MMD2e4':>7s} {'+-noise':>7s}")
    lines = ["SURFACE METRICS: each model's generated surface (marching cubes at 192^3 over [-1,1]^3, spacing 0.0105)",
             "vs the true mesh. Dev shapes, seed 0, 10,000 training steps. Chamfer, F-score, normal consistency and HD95",
             "use 20,000 samples per surface measured to the other continuous surface. MMD2e4: unbiased MMD^2 x 10^4,",
             "Gaussian kernel sigma 0.02, 8,192 samples per surface, mean of 3 draws. +-noise: two standard deviations",
             "of that mean when both samples come from the true surface; MMD2 inside it is at the noise level.",
             "", head]

    def line(name, label, r):
        return (f"{name:29s} {label:27s} {r['chamfer_l1']:8.5f} {r['fscore_01']:7.3f} {r['fscore_005']:8.3f} "
                f"{r['normal_consistency']:8.3f} {r['hd95']:7.4f} {r['mmd2'] * 1e4:7.3f} {r['mmd2_band'] * 1e4:7.3f}")
    for s in shapes:
        lines += [line(f"{SHORT[s]} ({s})", label, table[(s, mid)]) for _, mid, label in MODELS]
    lines += ["", "AVERAGE OVER THE SIX SHAPES", head]
    for _, mid, label in MODELS:
        lines.append(line("all six shapes", label,
                          {k: np.mean([table[(s, mid)][k] for s in shapes]) for k in table[(shapes[0], mid)]}))
    open(paths.ROOT / "results" / "surface_metrics.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines[-6:]))


if __name__ == "__main__":
    main()
