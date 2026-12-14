"""Evaluate the matched QK pilot and stable shifted follow-ups."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from moe.paths import DEV_DATA, RAW_MESHES, ROOT
from .combo_pilot import BANK_SIZES, FPS_SEED, build_bank, load_checkpoint, model_factory
from .common import DEFAULT_MESH, OUTPUTS, SEED
from .diagnostics import K, Field, boundary_probes, eikonal, stats
from .routing import NormalizedSparseRouter, ShiftedSparseRouter, content_scores
from .stability import NORMALIZATION_TOL, boundary_scores, timing, weight_errors, weights
from .training import BATCH, LEARNING_RATE, VALIDATE_EVERY, field_metrics
from baseline.sdf_baseline.data import load_dataset, sha256

ARMS = {"A": ("sparse", False, None), "B": ("sparse", False, 1.0),
        "C": ("shifted", True, None), "D": ("shifted", True, 1.0)}
STABLE_ARMS = {arm: ARMS[arm] for arm in ("C", "D")}
STABLE_ARMS.update(E=("shifted", True, 0.5), F=("shifted", True, 0.25))
STEPS, BANK = 2000, "sparse32k"


def load_arms(arms, tags, arrays, metadata, digest, steps, bank=BANK, mesh=DEFAULT_MESH):
    fields, trajectories = {}, {}
    for arm, (routing, stable, tau) in arms.items():
        shifted = routing == "shifted"
        routing_suffix = "_beta80" if shifted else ""
        option_suffix = ("_stable" if stable else "") + (f"_qk_tau{tau}" if tau is not None else "")
        stem = f"combo_{mesh}_{bank}_{routing}{routing_suffix}_steps{steps}_best_validation{option_suffix}"
        if tags[arm] is not None:
            stem += f"_{tags[arm]}"
        # Legacy reports predate the new flags. Only absent fields default to
        # original attention and legacy shifted geometry.
        defaults = dict(stable_shifted=False, qk_temperature=None,
                        content_temperature=1., content_attention="original") if tags[arm] is None else {}
        report = defaults | json.loads((OUTPUTS / f"{stem}.json").read_text())
        expected = dict(mesh=mesh, bank=bank, anchor_count=BANK_SIZES[bank], routing=routing,
                        stable_shifted=stable, qk_temperature=tau, active_experts=K,
                        retrieved_neighbors=K + shifted, beta=80. if shifted else None, seed=SEED,
                        fps_seed=FPS_SEED,
                        training_steps=steps, checkpoint_selection="best_validation",
                        validation_interval=VALIDATE_EVERY, dataset_sha256=digest,
                        source_sha256=metadata["source_sha256"], batch_size=BATCH,
                        learning_rate=LEARNING_RATE, optimizer="Adam", device="cpu", cpu_threads=1,
                        content_temperature=1. if tau is None else tau,
                        content_attention="l2_normalized" if tau is not None else "original")
        mismatches = {k: (report.get(k), v) for k, v in expected.items() if report.get(k) != v}
        if mismatches:
            raise ValueError(f"{arm}: saved settings differ from the matched protocol: {mismatches}")
        trajectory = json.loads((ROOT / report["loss_trajectory"]).read_text())
        grid = trajectory["validation"]
        if (len(trajectory["training_mae"]) != steps or
                [item["step"] for item in grid] != list(range(VALIDATE_EVERY, steps+1, VALIDATE_EVERY))):
            raise ValueError(f"{arm}: incomplete loss trajectory")
        if report["selected_step"] != min(grid, key=lambda r: r["validation_mae"])["step"]:
            raise ValueError(f"{arm}: checkpoint does not match the first validation minimum")
        for evaluation in (report["final_update"], report):
            model, index, config = load_checkpoint(ROOT / evaluation["checkpoint"])
            config = defaults | config
            recorded = {k: report[k] for k in expected if k != "validation_interval"}
            recorded.update(selected_step=evaluation["selected_step"], validation_mae=evaluation["validation_mae"])
            if any(config[k] != v for k, v in recorded.items()):
                raise ValueError(f"{arm}: checkpoint metadata mismatch")
            if shifted:
                correct_model = (isinstance(model, ShiftedSparseRouter) and model.stable == stable
                                 and model.qk_temperature == tau)
            elif tau is not None:
                correct_model = isinstance(model, NormalizedSparseRouter) and model.gate.qk_temperature == tau
            else:
                correct_model = not isinstance(model, (ShiftedSparseRouter, NormalizedSparseRouter))
            if not correct_model:
                raise ValueError(f"{arm}: checkpoint loader did not restore the routing configuration")
            field = Field(model, index, config, report)
            val = field.predict(arrays["val_x"]) - arrays["val_sdf"]
            scores = field_metrics(arrays["test_sdf"], field.predict(arrays["test_x"]))
            if scores != evaluation["test_metrics"] or float(torch.as_tensor(val).abs().mean()) != evaluation["validation_mae"]:
                raise ValueError(f"{arm}: loaded predictions do not reproduce saved metrics")
        fields[arm], trajectories[arm] = field, trajectory
        print(f"{arm}: verified loaded flags and saved metrics at update {report['selected_step']}", flush=True)
    return fields, trajectories


def verify_matching(arms, fields, arrays, metadata, steps, bank=BANK, mesh=DEFAULT_MESH):
    centers, normals = build_bank(arrays, metadata, mesh, bank, RAW_MESHES / f"{mesh}.stl")
    initial = None
    for arm, (routing, stable, tau) in arms.items():
        field = fields[arm]
        if not np.array_equal(field.index.centers, centers):
            raise ValueError(f"{arm}: checkpoint anchor bank differs")
        model = model_factory(routing, 80., stable=stable, qk_temperature=tau)(centers, normals, K, SEED)
        state = model.state_dict()
        if not torch.equal(field.model.gate.normals, state["gate.normals"]):
            raise ValueError(f"{arm}: checkpoint anchor normals differ")
        if initial is None:
            initial = state
        elif state.keys() != initial.keys() or any(not torch.equal(t, initial[k]) for k, t in state.items()):
            raise ValueError(f"{arm}: initial states differ")
    return dict(identical_reconstructed_initial_states=True,
                reconstructed_minibatch_indices_sha256=minibatch_digest(len(arrays["train_x"]), steps))


def minibatch_digest(train_count, steps):
    """Hash the CPU sample stream reconstructed from the trainer's RNG protocol."""
    generator = torch.Generator(device="cpu").manual_seed(SEED + 1729)
    stream = hashlib.sha256()
    for _ in range(0, steps, VALIDATE_EVERY):
        rows = torch.randint(train_count, (VALIDATE_EVERY, BATCH), generator=generator)
        stream.update(rows.numpy().astype("<i8", copy=False).tobytes())
    return stream.hexdigest()


def verify_short_prefix(short, trajectories, arrays, probes):
    digest = minibatch_digest(len(arrays["train_x"]), STEPS)
    if short["matching"]["reconstructed_minibatch_indices_sha256"] != digest:
        raise ValueError("The first 2,000 minibatches differ from the short-budget protocol")
    references = {}
    for arm, long in trajectories.items():
        row = short["arms"][arm]
        stem = Path(row["checkpoint"]).parent.name
        training_report = json.loads((OUTPUTS / f"{stem}.json").read_text())
        if training_report["checkpoint"] != row["checkpoint"]:
            raise ValueError(f"{arm}: short-budget report checkpoint differs")
        earlier = json.loads((ROOT / training_report["loss_trajectory"]).read_text())
        if (long["training_mae"][:STEPS] != earlier["training_mae"] or
                long["validation"][:STEPS // VALIDATE_EVERY] != earlier["validation"]):
            raise ValueError(f"{arm}: first 2,000 updates did not reproduce the short-budget trajectory")
        for (minus, plus, mi, pi), previous in zip(probes, row["boundary"]["probes"], strict=True):
            worst = previous["worst"]
            i = worst["index"]
            expected = [worst[k] for k in ("minus", "plus", "minus_ids", "plus_ids")]
            if [a[i].tolist() for a in (minus, plus, mi, pi)] != expected:
                raise ValueError(f"{arm}: probe coordinates differ from the short-budget reference")
        references[arm] = row
    return references, digest


@torch.inference_mode()
def attention(field, points, ids):
    model = field.model
    ids = ids[:, :field.k]
    x = torch.as_tensor(points, dtype=torch.float32)
    scores = content_scores(model.gate, x, torch.as_tensor(ids[:, :K]), field.config["qk_temperature"])
    w = weights(field, points, ids)
    error, failed = weight_errors(w)
    distribution = w[~failed].double()
    return dict(
        weight_errors=error,
        logits=dict(min=float(scores.min()), **stats(scores.numpy().reshape(-1))),
        logit_range_per_query=stats((scores.amax(dim=1) - scores.amin(dim=1)).numpy()),
        entropy_nats=stats((-torch.special.xlogy(distribution, distribution).sum(dim=1)).numpy()),
        entropy_excluded_rows=int(failed.sum()),
    )


def write_artifacts(output, reports, trajectories):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = []
    continuity = Figure(figsize=(9.5, 4.2), layout="constrained")
    loss = Figure(figsize=(9.5, 4.2), layout="constrained")
    FigureCanvasAgg(continuity)
    FigureCanvasAgg(loss)
    gap_axes = continuity.subplots(1, 2, sharex=True)
    loss_axes = loss.subplots(1, 2)
    for arm, report in reports["arms"].items():
        b = report["boundary"]["probes"]
        for ax, key in zip(gap_axes, ("p95", "max")):
            ax.loglog([p["actual_median"] for p in b], [p[key] for p in b], marker="o", label=arm)
            ax.set(xlabel="Median actual probe separation", ylabel=f"Absolute prediction gap ({key})")
            ax.grid(True, which="both", alpha=.25)
        t = trajectories[arm]
        avg_loss = np.array(t["training_mae"]).reshape(-1, VALIDATE_EVERY).mean(axis=1)
        steps = [r["step"] for r in t["validation"]]
        loss_axes[0].semilogy(steps, avg_loss, marker="o", label=arm)
        loss_axes[1].semilogy(steps, [r["validation_mae"] for r in t["validation"]], marker="o", label=arm)
        rows.append(summary_row(arm, report))
    rows.extend(summary_row(arm, row) for arm, row in reports.get("reference_32k", {}).items())
    gap_axes[0].legend()
    loss_axes[0].set(xlabel="Update", ylabel="Mean minibatch MAE over preceding 250 updates")
    loss_axes[1].set(xlabel="Update", ylabel="Validation MAE")
    loss_axes[0].legend()
    for ax in loss_axes:
        ax.grid(True, alpha=.25)
    with output.with_suffix(".json").open("x") as out:
        json.dump(reports, out, indent=2, allow_nan=False)
        out.write("\n")
    with output.with_suffix(".csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with output.with_name(output.name + "_continuity.png").open("xb") as out:
        continuity.savefig(out, dpi=170, format="png")
    with output.with_name(output.name + "_loss.png").open("xb") as out:
        loss.savefig(out, dpi=170, format="png")


def summary_row(arm, row):
    p = row["boundary"]["probes"][-1]
    a = row["attention"]["held_out"]
    latency = row.get("latency", {})
    config = row["config"]
    return dict(
        arm=arm, anchor_count=config["anchor_count"], routing=config["routing"],
        stable_shifted=config["stable_shifted"], qk_temperature=config["qk_temperature"],
        selected_step=config["selected_step"],
        **{f"validation_{key}": value for key, value in row["validation_field"].items()},
        **row["field"], eikonal_ad=row["eikonal"]["autograd_all"]["mean"],
        eikonal_fd=row["eikonal"]["finite_difference_all"]["mean"],
        eikonal_near_ad=row["eikonal"]["autograd_near"]["mean"],
        eikonal_near_fd=row["eikonal"]["finite_difference_near"]["mean"],
        smallest_probe=p["separation"], boundary_mean=p["mean"], boundary_p95=p["p95"],
        boundary_p99=p["p99"], boundary_max=p["max"],
        failed_boundaries=p["failed_boundaries"], failed_held_out_weights=a["weight_errors"]["failures"],
        same_point_max=row["boundary"]["same_point_fp64"]["max"],
        logit_range_median=a["logit_range_per_query"]["median"],
        logit_range_max=a["logit_range_per_query"]["max"], entropy_mean_nats=a["entropy_nats"]["mean"],
        training_seconds=row["training_seconds"], learned_parameters=row["learned_parameters"],
        forward_ms=latency.get("forward_only", {}).get("median_ms"),
        search_and_forward_ms=latency.get("including_retrieval", {}).get("median_ms"),
    )


def plot_validation_tradeoff(output, rows, short_rows=None):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.5, 4.2), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2, sharex=True)
    for (arm, row), color in zip(rows.items(), ("C0", "C1", "C2", "C3")):
        tau = row["config"]["qk_temperature"]
        label = f"{arm} · dot product" if tau is None else f"{arm} · QK τ={tau:g}"
        error = row["validation_field"]["field_mae"]
        probe = row["boundary"]["probes"][-1]
        for ax, metric in zip(axes, ("p95", "max")):
            if short_rows:
                short = short_rows[arm]
                ax.scatter(short["validation_field"]["field_mae"], short["boundary"]["probes"][-1][metric],
                           s=55, facecolors="none", edgecolors=color)
            ax.scatter(error, probe[metric], s=55, color=color, label=label)
            ax.set(xlabel="Validation field MAE", ylabel=f"Boundary gap ({metric})", yscale="log")
            ax.grid(True, which="both", alpha=.25)
    axes[0].legend(fontsize=8)
    title = "Stable shifted routing · validation boundaries at 2e-7 separation"
    if short_rows:
        title += "\nOpen markers: 2,000 updates · filled markers: 20,000 updates"
    figure.suptitle(title)
    with output.with_name(output.name + "_tradeoff.png").open("xb") as out:
        figure.savefig(out, dpi=170, format="png")


def write_budget_comparison(output, short_rows, long_rows):
    rows = []
    for arm in long_rows:
        for source in (short_rows, long_rows):
            r = source[arm]
            config = r["config"]
            p = r["boundary"]["probes"][-1]
            rows.append(dict(
                arm=arm, budget=config["training_steps"], qk_temperature=config["qk_temperature"],
                selected_step=config["selected_step"], validation_mae=r["validation_field"]["field_mae"],
                held_out_mae=r["field"]["field_mae"], held_out_rmse=r["field"]["rmse"],
                boundary_p95=p["p95"], boundary_max=p["max"],
                eikonal_ad=r["eikonal"]["autograd_all"]["mean"],
                eikonal_fd=r["eikonal"]["finite_difference_all"]["mean"],
            ))
    with output.with_name(output.name + "_budgets.csv").open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_density(output, low, high):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9.5, 6.7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2)
    for arm, label in (("C", "Stable shifted"), ("E", "Stable shifted + QK τ=0.5")):
        pair = [summary_row(arm, group[arm]) for group in (low, high)]
        panels = (("validation_field_mae", "Validation field MAE"),
                  ("boundary_max", "Maximum switch gap at 2e-7"),
                  ("eikonal_fd", "Validation Eikonal FD error"),
                  ("search_and_forward_ms", "Inference with retrieval (ms / 8,192 queries)"))
        for ax, (key, ylabel) in zip(axes.flat, panels):
            ax.plot([0, 1], [row[key] for row in pair], marker="o", label=label)
            ax.set(xticks=[0, 1], xticklabels=["32,768 anchors", "131,072 anchors"], ylabel=ylabel)
            ax.grid(True, alpha=.25)
    axes[0, 1].set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    with output.with_name(output.name + "_density.png").open("xb") as out:
        figure.savefig(out, dpi=170, format="png")


def evaluate_fields(fields, arrays, centers, probes, reference=None):
    minus, plus, mi, pi = probes[-1]
    rows = {}
    for arm, field in fields.items():
        r = field.report
        boundary = boundary_scores(field, centers, probes)
        if reference and arm in ("C", "D"):
            previous = reference["arms"][arm]["boundary"]["probes"]
            for actual, saved in zip(boundary["probes"], previous, strict=True):
                if actual["worst"] != saved["worst"] or actual["p95"] != saved["p95"]:
                    raise ValueError(f"{arm}: boundary probes did not reproduce the original pilot")
        rows[arm] = dict(
            checkpoint=r["checkpoint"], final_checkpoint=r["final_update"]["checkpoint"],
            final_update=r["final_update"],
            config=field.config, field=r["test_metrics"], training_seconds=r["training_seconds"],
            verified_checkpoint_metrics_and_flags=True,
            validation_field=field_metrics(arrays["val_sdf"], field.predict(arrays["val_x"])),
            learned_parameters=r["learned_parameters"], boundary=boundary,
            eikonal=eikonal(field, arrays["val_x"], arrays["val_sdf"]),
            attention=dict(
                held_out=attention(field, arrays["test_x"], field.index.query(arrays["test_x"], field.k)),
                validation=attention(field, arrays["val_x"], field.index.query(arrays["val_x"], field.k)),
                smallest_boundary_endpoints=attention(field, np.concatenate([minus, plus]),
                                                       np.concatenate([mi, pi])),
            ),
        )
        print(f"{arm}: matched diagnostics complete", flush=True)
    return rows


def evaluate_density(tag, reference_tag, output, arrays, metadata, digest):
    bank = "sparse128k"
    new = {arm: STABLE_ARMS[arm] for arm in ("C", "E")}
    historical = {"S": ("sparse", False, None), "L": ("shifted", False, None)}
    arms = historical | new
    tags = dict.fromkeys(historical) | dict.fromkeys(new, tag)
    fields, trajectories = load_arms(arms, tags, arrays, metadata, digest, 20000, bank)
    matching = verify_matching(arms, fields, arrays, metadata, 20000, bank)
    centers, probes, counts = boundary_probes(fields["C"].index, arrays["val_x"])
    earlier = json.loads((OUTPUTS / f"{reference_tag}.json").read_text())
    if (earlier["dataset_sha256"] != digest or
            earlier["matching"]["reconstructed_minibatch_indices_sha256"] !=
            matching["reconstructed_minibatch_indices_sha256"]):
        raise ValueError("32k dataset or minibatch sequence differs")
    low_fields, _ = load_arms(new, dict.fromkeys(new, reference_tag), arrays, metadata, digest, 20000)
    if not np.array_equal(low_fields["C"].index.centers, fields["C"].index.centers[:BANK_SIZES[BANK]]):
        raise ValueError("32k anchor bank is not a prefix of 131k")
    low = {arm: earlier["arms"][arm] for arm in new}
    for arm, field in low_fields.items():
        if low[arm]["checkpoint"] != field.report["checkpoint"] or low[arm]["field"] != field.report["test_metrics"]:
            raise ValueError(f"{arm}: saved 32k diagnostics do not match the loaded checkpoint")
    # Time both densities in the same session, before the analysis work.
    high_latency = timing(fields, arrays["val_x"])
    low_latency = timing(low_fields, arrays["val_x"])
    high = evaluate_fields(fields, arrays, centers, probes)
    for rows, timings in ((high, high_latency), (low, low_latency)):
        for arm, row in rows.items():
            row["latency"] = timings[arm]
    report = dict(
        run_tag=tag, reference_32k_tag=reference_tag, mesh=DEFAULT_MESH, dataset_sha256=digest,
        source_tags=tags, matching=matching, boundary_counts=counts,
        reference_32k_boundary_counts=earlier["boundary_counts"],
        boundary_source="validation, density-specific fifth-anchor bisectors",
        timing_protocol=dict(split="validation", queries=len(arrays["val_x"]), cpu_threads=1,
                             repeats=9, warmups=1),
        historical_131k=dict(
            S="Original sparse, inverse-distance weighting, four retrieved neighbors, no beta.",
            L="Original shifted, five retrieved neighbors, legacy arithmetic and epsilon, beta 80.",
            compatibility="Same bank, mesh, splits, seed, optimizer, budget and validation selection. "
                          "These earlier checkpoints are historical references; C and E isolate normalization.",
        ),
        weight_sum_tolerance=NORMALIZATION_TOL, arms=high, reference_32k=low,
    )
    write_artifacts(output, report, trajectories)
    plot_density(output, low, high)


def geometry_effects(rows):
    """Report directed within-mesh effects, including every switching scale."""
    keys = ("validation_field_mae", "validation_near_mae", "validation_rmse", "validation_exterior_p99",
            "validation_sign_accuracy", "field_mae", "near_mae", "rmse", "exterior_p99", "sign_accuracy",
            "eikonal_ad", "eikonal_fd", "eikonal_near_ad", "eikonal_near_fd",
            "training_seconds", "forward_ms", "search_and_forward_ms")
    combined = {}
    for arm, row in rows.items():
        summary = summary_row(arm, row)
        metrics = {key: summary[key] for key in keys}
        for probe in row["boundary"]["probes"]:
            at = f"{probe['separation']:g}"
            for stat in ("mean", "p95", "p99", "max", "failed_boundaries"):
                metrics[f"boundary_{stat}@{at}"] = probe[stat]
        combined[arm] = metrics
    results = []
    for baseline, arm in (("S", "C"), ("C", "E"), ("S", "E")):
        for metric, control in combined[baseline].items():
            value = combined[arm][metric]
            results.append(dict(baseline=baseline, arm=arm, metric=metric, baseline_value=control,
                                value=value, absolute_change=value-control,
                                percent_change=100*(value/control-1) if control else None))
    return results


def evaluate_geometry(tag, mesh, output, arrays, metadata, digest):
    bank = "sparse128k"
    arms = {"S": ("sparse", False, None), **{arm: STABLE_ARMS[arm] for arm in ("C", "E")}}
    tags = dict.fromkeys(arms, tag)
    fields, trajectories = load_arms(arms, tags, arrays, metadata, digest, 20000, bank, mesh)
    matching = verify_matching(arms, fields, arrays, metadata, 20000, bank, mesh)
    centers, probes, counts = boundary_probes(fields["C"].index, arrays["val_x"])
    latency = timing(fields, arrays["val_x"])
    rows = evaluate_fields(fields, arrays, centers, probes)
    for arm, row in rows.items():
        row["latency"] = latency[arm]
    effects = geometry_effects(rows)
    report = dict(
        run_tag=tag, mesh=mesh, dataset_sha256=digest, source_sha256=metadata["source_sha256"],
        matching=matching, boundary_counts=counts, boundary_source="validation",
        timing_protocol=dict(split="validation", queries=len(arrays["val_x"]), cpu_threads=1,
                             repeats=9, warmups=1),
        weight_sum_tolerance=NORMALIZATION_TOL, arms=rows, paired_effects=effects,
    )
    write_artifacts(output, report, trajectories)
    with output.with_name(output.name + "_paired.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(effects[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(effects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True, help="Tag used to train the new arms")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stable-reference-tag",
                      help="Compare new temperatures 0.5 and 0.25 with stable arms C and D from this pilot")
    mode.add_argument("--short-budget-tag",
                      help="Evaluate 20,000-update stable arms C, E and F against this 2,000-update study")
    mode.add_argument("--density-reference-tag",
                      help="Evaluate 131k anchors against stable arms from this 32k long-budget study")
    mode.add_argument("--geometry-mesh", choices=("400237", "1036318"),
                      help="Evaluate the frozen 131k generalization protocol on this mesh")
    args = parser.parse_args()
    if not re.fullmatch(r"qk_pilot(?:_[a-zA-Z0-9_-]+)?", args.run_tag):
        parser.error("Use a qk_pilot run tag")
    reference_tag = args.stable_reference_tag
    comparison_tag = reference_tag or args.short_budget_tag or args.density_reference_tag
    if comparison_tag and (comparison_tag == args.run_tag or
                           not re.fullmatch(r"qk_pilot(?:_[a-zA-Z0-9_-]+)?", comparison_tag)):
        parser.error("Use a separate qk_pilot reference tag")
    output = OUTPUTS / args.run_tag
    if any(OUTPUTS.glob(args.run_tag + ".*")) or any(OUTPUTS.glob(args.run_tag + "_*")):
        parser.error("Pilot evaluation outputs already exist")
    torch.set_num_threads(1)
    mesh = args.geometry_mesh or DEFAULT_MESH
    dataset = DEV_DATA / f"{mesh}.npz"
    arrays, metadata = load_dataset(dataset)
    digest = sha256(dataset)
    if args.geometry_mesh:
        evaluate_geometry(args.run_tag, mesh, output, arrays, metadata, digest)
        return
    if args.density_reference_tag:
        evaluate_density(args.run_tag, args.density_reference_tag, output, arrays, metadata, digest)
        return
    arms = STABLE_ARMS if reference_tag else ARMS
    steps = STEPS
    if args.short_budget_tag:
        arms = {arm: STABLE_ARMS[arm] for arm in ("C", "F", "E")}
        steps = 20000
    tags = {arm: reference_tag if reference_tag and arm in ("C", "D") else args.run_tag for arm in arms}
    fields, trajectories = load_arms(arms, tags, arrays, metadata, digest, steps)
    match = verify_matching(arms, fields, arrays, metadata, steps)
    centers, probes, counts = boundary_probes(next(iter(fields.values())).index, arrays["val_x"])
    short_rows = None
    if comparison_tag:
        reference = json.loads((OUTPUTS / f"{comparison_tag}.json").read_text())
        if reference["dataset_sha256"] != digest or reference["boundary_counts"] != counts:
            raise ValueError("Dataset or boundary selection differs from the original pilot")
        if reference_tag and reference["matching"] != match:
            raise ValueError("Initialization or minibatch stream differs from the original pilot")
        if args.short_budget_tag:
            short_rows, prefix_digest = verify_short_prefix(reference, trajectories, arrays, probes)
            match.update(short_budget_loss_prefix_verified=True,
                         short_prefix_minibatch_indices_sha256=prefix_digest)
    rows = evaluate_fields(fields, arrays, centers, probes, reference if reference_tag else None)
    report = dict(run_tag=args.run_tag, source_tags=tags, mesh=DEFAULT_MESH, dataset_sha256=digest,
                  boundary_source="validation", eikonal_source="validation",
                  boundary_counts=counts, weight_sum_tolerance=NORMALIZATION_TOL, matching=match, arms=rows)
    if args.short_budget_tag:
        report["short_budget_tag"] = args.short_budget_tag
    write_artifacts(output, report, trajectories)
    if comparison_tag:
        plot_validation_tradeoff(output, rows, short_rows)
    if short_rows:
        write_budget_comparison(output, short_rows, rows)


if __name__ == "__main__":
    main()
