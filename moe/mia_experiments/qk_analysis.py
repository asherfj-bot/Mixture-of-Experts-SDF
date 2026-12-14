"""Analyze content attention in the saved shifted checkpoints without fitting."""

import copy
from io import BytesIO
import json

import numpy as np
import torch
from scipy.stats import spearmanr

from moe.paths import DEV_DATA
from .combo_pilot import load_checkpoint, model_factory
from .common import DEFAULT_MESH, OUTPUTS
from .diagnostics import BANKS, K, Field, boundary_probes, stats, values_and_gradient, verify_fields
from .routing import stable_shifted_weights
from .stability import weight_errors
from baseline.sdf_baseline.data import load_dataset, sha256

STEM = f"qk_analysis_{DEFAULT_MESH}"


@torch.inference_mode()
def attention(field, points, ids):
    model = field.model
    x = torch.as_tensor(points)
    rows = torch.as_tensor(ids)
    sites = model.gate.centers[rows]
    q, k = model.gate.query(x), model.gate.keys[rows[:, :K]]
    scores = (q[:, None] * k).sum(-1) / model.gate.temperature
    off = x[:, None] - sites
    weight = model.routing_weights(x, sites, off, scores).double()
    d = {
        "query_norm": q.norm(dim=-1).numpy(),
        "active_key_norm": k.norm(dim=-1).numpy(),
        "content_logit": scores.numpy(),
        "content_min": scores.amin(dim=-1).numpy(),
        "content_max": scores.amax(dim=-1).numpy(),
        "content_range": (scores.amax(dim=-1) - scores.amin(dim=-1)).numpy(),
        "fourth_minus_best_other_logit": (scores[:, -1] - scores[:, :-1].amax(dim=-1)).numpy(),
        "largest_weight": weight.amax(dim=-1).numpy(),
        "fourth_weight": weight[:, -1].numpy(),
        "entropy_nats": -torch.special.xlogy(weight, weight).sum(-1).numpy(),
        "effective_experts": weight.square().sum(-1).reciprocal().numpy(),
    }
    # Legacy negative weights have no probability entropy, so report their
    # frequency separately without treating them as a probability distribution.
    legacy = copy.copy(model)
    legacy.stable = False
    w0 = legacy.routing_weights(x, sites, off, scores)
    d["legacy_weight_failures"], _ = weight_errors(w0)
    return d


def summarize(values, subset):
    return {k: stats(v[subset].reshape(-1)) for k, v in values.items() if isinstance(v, np.ndarray)}


def correlations(target, **predictors):
    return {name: float(spearmanr(target, value).statistic) for name, value in predictors.items()}


def evaluate_bank(field, arrays, previous):
    points = arrays["test_x"]
    near = np.abs(arrays["test_sdf"]) <= .05
    ids = field.index.query(points, field.k)
    ordinary = attention(field, points, ids)
    _, g = values_and_gradient(field.model, points, ids, torch.float32)
    ordinary["ad_eikonal_error"] = np.abs(np.linalg.norm(g, axis=1) - 1)
    names = ("query_norm", "content_max", "content_range", "fourth_minus_best_other_logit", "effective_experts")
    result = dict(
        temperature=field.model.gate.temperature,
        checkpoint=field.report["checkpoint"],
        all_key_norms=stats(field.model.gate.keys.detach().norm(dim=-1).numpy()),
        held_out=summarize(ordinary, slice(None)),
        held_out_legacy_weight_failures=ordinary["legacy_weight_failures"],
        held_out_eikonal_spearman={
            name: correlations(ordinary["ad_eikonal_error"][mask], **{k: ordinary[k][mask] for k in names})
            for name, mask in (("all", slice(None)), ("near", near), ("far", ~near))
        },
    )
    centers, probes, counts = boundary_probes(field.index, arrays["val_x"])
    if counts != previous["counts"]:
        raise ValueError("Boundary coordinates differ from the stability study")
    minus, plus, mi, pi = probes[-1]
    combined = attention(field, np.concatenate((minus, plus)), np.concatenate((mi, pi)))
    n = len(minus)
    ym, gm = values_and_gradient(field.model, minus, mi, torch.float32)
    yp, gp = values_and_gradient(field.model, plus, pi, torch.float32)
    delta = np.abs(ym.astype(np.float64) - yp)
    combined["ad_eikonal_error"] = np.abs(np.linalg.norm(np.concatenate((gm, gp)), axis=1) - 1)
    boundary_names = ("query_norm", "content_max", "content_range", "fourth_minus_best_other_logit",
                      "fourth_weight", "ad_eikonal_error")
    predictors = {k: np.maximum(combined[k][:n], combined[k][n:]) for k in boundary_names}
    worst = delta >= np.quantile(delta, .99)
    examples = {}
    for variant in ("shifted", "stable"):
        example = previous["variants"][variant]["boundary"]["probes"][-1]["worst"]
        i = example["index"]
        if minus[i].tolist() != example["minus"] or plus[i].tolist() != example["plus"]:
            raise ValueError("Worst boundary example was not reproduced")
        examples[variant] = dict(index=i, center=centers[i].tolist(), stable_gap=float(delta[i]),
                                 previous_gap=abs(example["minus_value"] - example["plus_value"]),
                                 endpoints={k: v[[i, i+n]].tolist() for k, v in combined.items()
                                            if isinstance(v, np.ndarray)})
    result.update(
        boundary_count=n, boundary_endpoints=summarize(combined, slice(None)),
        boundary_legacy_weight_failures=combined["legacy_weight_failures"],
        worst_one_percent_count=int(worst.sum()),
        worst_one_percent_endpoints=summarize(combined, np.tile(worst, 2)),
        boundary_gap_spearman=correlations(delta, **predictors),
        examples=examples,
    )
    return result, ordinary, combined, delta, predictors


def check_cutoff_backward():
    # With the other weights fixed, a positive cutoff gap has a nonzero
    # derivative even when its outgoing expert receives almost no weight.
    gaps = torch.tensor([[.03, .02, .01, gap] for gap in (1e-6, 1e-12, 1e-20, 0)],
                        dtype=torch.float64, requires_grad=True)
    content = torch.tensor([[.2, -.5, .1, .9]] * len(gaps), dtype=torch.float64, requires_grad=True)
    weights = stable_shifted_weights(gaps, content, 80.)
    dg, dc = torch.autograd.grad(weights[:, -1].sum(), (gaps, content))
    if not (torch.isfinite(dg).all() and torch.isfinite(dc).all() and
            (dg[:-1, -1] > 0).all() and weights[-1, -1] == 0 and dg[-1, -1] == 0):
        raise AssertionError("Nonfinite or invalid cutoff gradients")
    torch.testing.assert_close(weights.sum(1), torch.ones(len(gaps), dtype=gaps.dtype))
    # Verify the positive-gap derivative against finite differences strictly
    # inside a valid branch. At the exact tie the masked derivative is a convention.
    check = gaps.detach()[:1].requires_grad_()
    if not torch.autograd.gradcheck(lambda g: stable_shifted_weights(g, content[:1].detach(), 80.),
                                    (check,), eps=1e-8):
        raise AssertionError("Near-cutoff finite-difference gradient check failed")
    return dict(outgoing_weights=weights[:, -1].detach().tolist(),
                outgoing_gap_derivatives=dg[:, -1].tolist(), finite_difference_check=True)


def check_pilot_backward(field, arrays):
    """Use a real minibatch to check all arms without creating an optimizer."""
    centers, normals = field.model.gate.centers, field.model.gate.normals
    x0 = torch.as_tensor(arrays["train_x"][:512], dtype=torch.float32)
    target = torch.as_tensor(arrays["train_sdf"][:512], dtype=torch.float32)
    initial = None
    results = {}
    for routing in ("sparse", "shifted"):
        stable = routing == "shifted"
        ids = torch.as_tensor(field.index.query(x0.numpy(), K + stable))
        for tau in (None, 1.0):
            factory = model_factory(routing, 80., stable=stable, qk_temperature=tau)
            net = factory(centers, normals, K, 0).train()
            state = net.state_dict()
            if initial is None:
                initial = state
            elif state.keys() != initial.keys() or any(not torch.equal(v, initial[k]) for k, v in state.items()):
                raise AssertionError("Pilot arms do not share identical initial weights")
            x = x0.clone().requires_grad_()
            prediction = net(x, ids)
            loss = (prediction - target).abs().mean()
            loss.backward()
            named = list(net.named_parameters())
            gradients = [p.grad for _, p in named] + [x.grad]
            if not torch.isfinite(loss) or any(g is None or not torch.isfinite(g).all() for g in gradients):
                raise FloatingPointError(f"Nonfinite or missing {routing} gradients at QK temperature {tau}")
            # New settings must survive the checkpoint format with no migration
            # to the old state dictionaries.
            checkpoint = BytesIO()
            config = dict(routing=routing, beta=80. if stable else None, stable_shifted=stable,
                          qk_temperature=tau, active_experts=K, seed=0)
            torch.save(dict(config=config, model_state_dict=state), checkpoint)
            checkpoint.seek(0)
            restored, _, _ = load_checkpoint(checkpoint)
            torch.testing.assert_close(restored(x0, ids), prediction.detach(), atol=0, rtol=0)
            results[f"{routing}_{'original' if tau is None else 'normalized'}"] = dict(
                batch_size=len(x), qk_temperature=tau, loss=float(loss.detach()),
                finite_gradients=True, identical_initial_state=True, checkpoint_round_trip=True,
                max_absolute_gradient=max(float(g.abs().max()) for g in gradients),
            )
    return results


def main():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    torch.set_num_threads(1)
    dataset = DEV_DATA / f"{DEFAULT_MESH}.npz"
    arrays, metadata = load_dataset(dataset)
    digest = sha256(dataset)
    fields = verify_fields(arrays, digest, metadata)
    previous = json.loads((OUTPUTS / f"stability_{DEFAULT_MESH}.json").read_text())
    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    panels = fig.subplots(2, 2)
    report = dict(mesh=DEFAULT_MESH, dataset_sha256=digest, geometry="stable_shifted", banks={})
    for (bank, count), (scatter, hist) in zip(BANKS.items(), panels):
        original = fields[bank, "shifted"]
        model = copy.deepcopy(original.model)
        model.stable = True
        field = Field(model, original.index, original.config, original.report)
        result, held, boundary, delta, predictors = evaluate_bank(field, arrays, previous["banks"][bank])
        report["banks"][bank] = result
        valid = delta > 0
        scatter.scatter(predictors["fourth_minus_best_other_logit"][valid], delta[valid],
                        s=5, alpha=.20, linewidths=0)
        for kind, example in result["examples"].items():
            i = example["index"]
            scatter.scatter(predictors["fourth_minus_best_other_logit"][i], delta[i], s=28,
                            label=f"Legacy worst" if kind == "shifted" else "Stable worst")
        scatter.set(title=f"{count:,} anchors", xlabel="Fourth logit − highest surviving logit",
                    ylabel="Stable gap at smallest probe", yscale="log")
        scatter.legend()
        bins = np.linspace(1, K, 31)
        worst = np.tile(delta >= np.quantile(delta, .99), 2)
        hist.hist([held["effective_experts"], boundary["effective_experts"][worst]],
                  bins=bins, weights=[np.full(len(held["effective_experts"]), 1/len(held["effective_experts"])),
                                       np.full(worst.sum(), 1/worst.sum())],
                  label=("Held-out queries", "Top 1% gap endpoints"), histtype="step", linewidth=1.8)
        hist.set(xlabel="Effective experts (inverse sum of squared weights)", ylabel="Fraction per bin")
        hist.legend()
    report["sanity_checks"] = dict(
        cutoff_backward=check_cutoff_backward(),
        matched_pilot_backward=check_pilot_backward(fields["sparse32k", "shifted"], arrays),
    )
    (OUTPUTS / f"{STEM}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    fig.savefig(OUTPUTS / f"{STEM}.png", dpi=170)


if __name__ == "__main__":
    main()
