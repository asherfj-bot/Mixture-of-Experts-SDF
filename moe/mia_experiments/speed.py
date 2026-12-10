"""Measure synthetic LocalMoE forward and brute-force neighbor-search costs."""

from time import perf_counter

import torch

from moe.local_moe import LocalMoE
from .common import COMPACT_COUNT, SEED

QUERY_COUNT = 2000
BANK_SIZES = (128, 256, 512, 1024, 2048, 4096)
ACTIVE_COUNTS = (2, 4, 8, 16, 32)


def make_model(count, active):
    centers = torch.nn.functional.normalize(torch.randn(count, 3), dim=1)
    frames = torch.eye(3).expand(count, -1, -1).clone()
    shape_ops = torch.zeros(count, 3, 3)
    kappas = torch.zeros(count, 2)
    return LocalMoE(
        centers, centers.clone(), frames, shape_ops, kappas,
        k_top=active, base="tangent", residual_input="local", code_dim=8, keys="code",
        width=64, depth=2, query_dim=32, tau=1.0, beta_init=80.0, learn_beta=False,
        use_attention_mlp=True, weighting="shifted",
    ).eval()


def benchmark(call, repeats):
    for _ in range(3):
        call()
    start = perf_counter()
    for _ in range(repeats):
        call()
    return (perf_counter() - start) / repeats


def print_row(count, active, seconds):
    print(f"{count:7d} {active:7d} {1000 * seconds:12.2f} {QUERY_COUNT / seconds:15.0f}")


def print_heading(title):
    print(f"\n{title}")
    print(f"{'K':>7} {'k':>7} {'time (ms)':>12} {'queries/sec':>15}")


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x = torch.randn(QUERY_COUNT, 3)

    print_heading("LocalMoE forward, varying bank size")
    for count in BANK_SIZES:
        model = make_model(count, 4)
        print_row(count, 4, benchmark(lambda: model(x), repeats=10))

    print_heading("LocalMoE forward, varying active experts")
    for active in ACTIVE_COUNTS:
        model = make_model(COMPACT_COUNT, active)
        print_row(COMPACT_COUNT, active, benchmark(lambda: model(x), repeats=10))

    print_heading("Brute-force neighbor search only (includes fifth site for cutoff)")
    for count in BANK_SIZES:
        centers = torch.randn(count, 3)
        elapsed = benchmark(lambda: torch.topk(torch.cdist(x, centers).square(), 5,
                                               dim=1, largest=False), repeats=20)
        print_row(count, 4, elapsed)


if __name__ == "__main__":
    main()
