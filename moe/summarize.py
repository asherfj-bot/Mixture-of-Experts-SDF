"""All development runs at a given step count vs the plain MLP (B0_mlp, seed 0).
usage: python summarize.py [STEPS=3000] [SPLIT=val]
"""
import glob, json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
steps = sys.argv[1] if len(sys.argv) > 1 else "3000"
split = sys.argv[2] if len(sys.argv) > 2 else "val"
rows = collections.defaultdict(dict)
for f in glob.glob(str(paths.RUNS / "dev" / f"*_n{steps}.json")):
    r = json.load(open(f)); rows[(r["variant"], r["seed"])][r["shape"]] = r
shapes = ["69880", "51808", "400237", "105414", "1036318", "96779"]
base = {s: rows[("B0_mlp", 0)][s][split] for s in shapes if s in rows.get(("B0_mlp", 0), {})}
print(f"{split.upper()} at {steps} steps: mean over shapes (near / all / far MAE), wins vs B0 on near & all")
for (v, seed), d in sorted(rows.items()):
    if len(d) < 6: print(f"{v:28s} s{seed}: {len(d)}/6 done"); continue
    m = lambda k: sum(d[s][split][k] for s in shapes) / 6
    wn = sum(d[s][split]["near_mae"] < base[s]["near_mae"] for s in shapes) if len(base) == 6 else -1
    wa = sum(d[s][split]["mae"] < base[s]["mae"] for s in shapes) if len(base) == 6 else -1
    print(f"{v:28s} s{seed}: near {m('near_mae'):.5f}  all {m('mae'):.5f}  far {m('far_mae'):.5f}  "
          f"wins near {wn}/6 all {wa}/6  params {d[shapes[0]]['params']}  "
          f"{sum(d[s]['train_seconds'] for s in shapes)/6:.0f}s/run")
