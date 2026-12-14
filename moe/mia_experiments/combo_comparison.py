"""Combine the completed 2,000- and 20,000-update reports for mesh 69880."""

import csv
import json

from .common import DEFAULT_MESH, OUTPUTS

METRICS = ("field_mae", "near_mae", "rmse", "outside_mae", "exterior_p99", "sign_accuracy")
SETTINGS = {
    "mesh": DEFAULT_MESH, "seed": 0, "fps_seed": 2026, "active_experts": 4,
    "batch_size": 512, "optimizer": "Adam", "learning_rate": 0.001,
    "device": "cpu", "cpu_threads": 1, "key_dimension": 32,
}
BANKS = {"c6": 2048, "sparse32k": 32768, "sparse128k": 131072}


def main():
    rows = []
    digests = None
    for steps, banks in ((2000, ("c6", "sparse32k")), (20000, ("sparse32k", "sparse128k"))):
        selection = "best_validation" if steps == 20000 else "final_update"
        for bank in banks:
            for routing in ("sparse", "shifted"):
                shifted = routing == "shifted"
                stem = f"combo_{DEFAULT_MESH}_{bank}_{routing}"
                if shifted:
                    stem += "_beta80"
                stem += f"_steps{steps}"
                if steps == 20000:
                    stem += "_best_validation"
                path = OUTPUTS / f"{stem}.json"
                report = json.loads(path.read_text(encoding="utf-8"))
                expected = dict(SETTINGS, training_steps=steps, bank=bank, routing=routing,
                                beta=80 if shifted else None, anchor_count=BANKS[bank],
                                retrieved_neighbors=4 + shifted, checkpoint_selection=selection)
                for key, value in expected.items():
                    if report[key] != value:
                        raise ValueError(f"{path.name}: expected {key}={value!r}, got {report[key]!r}")
                current = report["dataset_sha256"], report["source_sha256"]
                if digests is not None and digests != current:
                    raise ValueError(f"{path.name}: dataset or mesh digest differs")
                digests = current
                evaluations = [(selection, report)]
                if steps == 20000:
                    evaluations.append(("final_update", report["final_update"]))
                for mode, evaluation in evaluations:
                    rows.append(dict(
                        mesh=DEFAULT_MESH, training_steps=steps, anchor_count=BANKS[bank],
                        routing=routing, beta=report["beta"], checkpoint_selection=mode,
                        evaluated_step=evaluation.get("selected_step", steps),
                        validation_mae=evaluation["validation_mae"],
                        **{metric: evaluation["test_metrics"][metric] for metric in METRICS},
                        training_seconds=report["training_seconds"],
                        learned_parameters=report["learned_parameters"],
                        checkpoint=evaluation.get("checkpoint"),
                    ))
    path = OUTPUTS / f"combo_{DEFAULT_MESH}_steps2000_vs_20000.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
