"""Shared fixed-update fitting for the sparse-router pilots."""

from time import perf_counter

import torch

from .common import SEED, use_reference

use_reference()
from baseline.sdf_baseline.run import seed_everything
from experiments.sparse_learned_router.fit import BATCH, BLOCK, VALIDATE_EVERY, Fit, Selection, snapshot
from experiments.sparse_learned_router.geometry import NeighborIndex
from experiments.sparse_learned_router.run import field_metrics, predict

ACTIVE_EXPERTS = 4
LEARNING_RATE = 0.001
FINAL_UPDATE = "final_update"
BEST_VALIDATION = "best_validation"


class PilotFit(Fit):
    """Provide an explicit bank and reuse the reference training and validation."""

    def __init__(self, arrays, centers, normals, model_factory, retrieval_k=ACTIVE_EXPERTS):
        self.device = torch.device("cpu")
        seed_everything(SEED)
        self.tree = NeighborIndex(centers)
        self.ids = {
            split: torch.as_tensor(self.tree.query(arrays[f"{split}_x"], retrieval_k))
            for split in ("train", "val", "test")
        }
        self.net = model_factory(centers, normals, ACTIVE_EXPERTS, SEED).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=LEARNING_RATE)
        self.generator = torch.Generator(device="cpu").manual_seed(SEED + 1729)
        self.data = {
            key: torch.as_tensor(arrays[key], dtype=torch.float32, device=self.device)
            for key in ("train_x", "train_sdf", "val_x", "val_sdf")
        }

    def train_block(self, steps=BLOCK):
        """Record the reference minibatch L1 objective before each Adam update."""
        self.net.train()
        x, y = self.data["train_x"], self.data["train_sdf"]
        batches = torch.randint(len(x), (steps, BATCH), generator=self.generator).to(self.device)
        losses = []
        for rows in batches.unbind():
            loss = (self.net(x[rows], self.ids["train"][rows]).reshape(-1) - y[rows]).abs().mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(float(loss.detach()))
        return losses

    def results(self, arrays, steps, setup_seconds, *, selection=FINAL_UPDATE, save_checkpoint=None):
        if selection not in (FINAL_UPDATE, BEST_VALIDATION):
            raise ValueError(f"Unknown checkpoint selection {selection!r}")
        best = Selection([steps])
        trajectory = {"training_mae": [], "validation": []}
        training_seconds = 0.0
        for start_step in range(0, steps, VALIDATE_EVERY):
            step = min(start_step + VALIDATE_EVERY, steps)
            start = perf_counter()
            trajectory["training_mae"].extend(self.train_block(step - start_step))
            training_seconds += perf_counter() - start
            validation_mae = self.validate()
            record = dict(step=step, validation_mae=validation_mae)
            trajectory["validation"].append(record)
            if selection == BEST_VALIDATION:
                best.consider(step, training_seconds, validation_mae, lambda: snapshot(self.net), step)
            if step != steps:
                print(f"Update {step:,}/{steps:,} | validation MAE {validation_mae:.8f}", flush=True)

        final = self.evaluate(arrays, record)
        final_path = save_checkpoint("final", record, self.net.state_dict()) if save_checkpoint else None
        selected = final
        selected_path = final_path
        if selection == BEST_VALIDATION:
            winner, state = best.by_limit[steps]
            if winner["step"] != steps:
                self.net.load_state_dict(state)
                selected = self.evaluate(arrays, winner)
                if save_checkpoint:
                    selected_path = save_checkpoint("best", winner, state)
        return dict(
            setup_seconds=setup_seconds,
            training_seconds=training_seconds,
            **selected,
            checkpoint=selected_path,
            final_update=dict(**final, checkpoint=final_path),
            validation_interval=VALIDATE_EVERY,
            loss_trajectory=trajectory,
        )

    def evaluate(self, arrays, record):
        prediction = predict(self.net, self.tree, arrays["test_x"], self.device, ids=self.ids["test"])
        return dict(
            selected_step=record["step"],
            validation_mae=record["validation_mae"],
            test_metrics=field_metrics(arrays["test_sdf"], prediction),
        )
