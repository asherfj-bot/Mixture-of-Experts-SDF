"""Verify and summarize the four compact/32k pilot reports."""

import argparse
import csv
import json

from .common import DEFAULT_MESH, OUTPUTS

ARMS = {
    "A": ("c6", "sparse", None, 2048),
    "B": ("c6", "shifted", 80, 2048),
    "C": ("sparse32k", "sparse", None, 32768),
    "D": ("sparse32k", "shifted", 80, 32768),
}
METRICS = ("field_mae", "near_mae", "rmse", "outside_mae", "exterior_p99", "sign_accuracy")
COLUMNS = (
    "bank", "routing", "beta", "anchor_count", "learned_parameters", *METRICS,
    "setup_seconds", "training_seconds", "state_dict_bytes", "anchor_bank_bytes",
)
SHARED = {
    "seed": 0, "fps_seed": 2026, "optimizer": "Adam", "learning_rate": 0.001,
    "batch_size": 512, "active_experts": 4, "key_dimension": 32,
    "checkpoint_selection": "final_update", "device": "cpu", "cpu_threads": 1,
}
COMPARISON_METRICS = (
    "field_mae", "near_mae", "rmse", "exterior_p99", "learned_parameters", "anchor_bank_bytes",
)


def load_arms(mesh, steps):
    rows = {}
    shared_digests = None
    for arm, (bank, routing, beta, count) in ARMS.items():
        suffix = f"_beta{beta}" if beta is not None else ""
        path = OUTPUTS / f"combo_{mesh}_{bank}_{routing}{suffix}_steps{steps}.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        expected = dict(SHARED, mesh=mesh, training_steps=steps, bank=bank, routing=routing,
                        beta=beta, anchor_count=count, retrieved_neighbors=4 + int(beta is not None))
        for key, value in expected.items():
            if report[key] != value:
                raise ValueError(f"{path.name}: expected {key}={value!r}, got {report[key]!r}")
        digests = report["dataset_sha256"], report["source_sha256"]
        if shared_digests is not None and digests != shared_digests:
            raise ValueError(f"{path.name}: dataset or mesh digest differs across arms")
        shared_digests = digests
        merged = {**report, **report["test_metrics"]}
        rows[arm] = {key: merged[key] for key in COLUMNS}
    return rows


def print_table(rows):
    # Transpose for a terminal-width table while keeping one arm per CSV row.
    print(f"{'Metric':<20}" + "".join(f"{arm:>13}" for arm in rows))
    for column in COLUMNS:
        values = []
        for row in rows.values():
            value = row[column]
            if value is None:
                text = "—"
            elif isinstance(value, float):
                text = f"{value:.6f}"
            else:
                text = str(value)
            values.append(f"{text:>13}")
        print(f"{column:<20}" + "".join(values))


def print_comparisons(rows):
    pairs = (
        ("A", "B", "Shifted routing at 2,048 anchors"),
        ("C", "D", "Shifted routing at 32,768 anchors"),
        ("A", "C", "32k augmented bank with sparse routing"),
        ("B", "D", "32k augmented bank with shifted routing"),
    )
    for baseline, treatment, label in pairs:
        print(f"\n{baseline} → {treatment}  {label}")
        for key in COMPARISON_METRICS:
            before, after = rows[baseline][key], rows[treatment][key]
            if before == after:
                change = "unchanged (0.00%)"
            elif before == 0:
                change = "percentage undefined (zero baseline)"
            else:
                delta = 100 * (after - before) / before
                direction = "increased" if delta > 0 else "reduced"
                change = f"{direction} by {abs(delta):.2f}%"
            print(f"  {key:<20} {change}")


def save_figure(rows, path, mesh, steps):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for arm, row in rows.items():
        sparse = row["routing"] == "sparse"
        x, y = row["learned_parameters"], row["field_mae"]
        ax.scatter(x, y, color="tab:blue" if sparse else "tab:orange", s=60)
        label = f"{arm}  {row['anchor_count']:,} · {row['routing']}"
        left = row["bank"] == "c6"
        ax.annotate(label, (x, y), xytext=(8 if left else -8, -5 if sparse else 8),
                    textcoords="offset points", ha="left" if left else "right")
    ax.set(xlabel="Learned parameters", ylabel="Held-out field MAE",
           title=f"Mesh {mesh} · {steps:,} updates")
    ax.margins(y=0.12)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value / 1000:g}k"))
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", default=DEFAULT_MESH)
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    rows = load_arms(args.mesh, args.steps)
    stem = f"combo_{args.mesh}_steps{args.steps}"
    csv_path = OUTPUTS / f"{stem}_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows.values())
    print_table(rows)
    print_comparisons(rows)
    figure = OUTPUTS / f"{stem}_params_vs_mae.png"
    save_figure(rows, figure, args.mesh, args.steps)
    print(f"\nSaved {csv_path}\nSaved {figure}")


if __name__ == "__main__":
    main()
