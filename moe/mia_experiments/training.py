"""Shared fixed-update fitting for the sparse-router pilots."""

from time import perf_counter

import torch

from .common import SEED, use_reference

use_reference()
from baseline.sdf_baseline.run import seed_everything
from experiments.sparse_learned_router.fit import BATCH, Fit
from experiments.sparse_learned_router.geometry import NeighborIndex
from experiments.sparse_learned_router.run import field_metrics, predict

ACTIVE_EXPERTS = 4
LEARNING_RATE = 0.001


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

    def results(self, arrays, steps, setup_seconds):
        start = perf_counter()
        self.train_block(steps)
        train_seconds = perf_counter() - start
        prediction = predict(self.net, self.tree, arrays["test_x"], self.device, ids=self.ids["test"])
        return dict(
            setup_seconds=setup_seconds,
            training_seconds=train_seconds,
            validation_mae=self.validate(),
            test_metrics=field_metrics(arrays["test_sdf"], prediction),
        )
