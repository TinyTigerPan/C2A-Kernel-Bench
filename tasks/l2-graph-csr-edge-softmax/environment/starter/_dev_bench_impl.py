#!/usr/bin/env python3
"""Public dev correctness & latency benchmark for L2 csr_edge_softmax."""
import argparse
import math
import sys
import torch
import torch_npu  # noqa: F401
from solution import csr_edge_softmax


def make_csr_graph(
    N: int,
    E: int,
    H: int,
    seed: int,
    hub_max_deg: int = 0,
    zero_frac: float = 0.02,
    device="npu:0",
):
    if N == 0 or E == 0:
        row_ptr = torch.zeros(N + 1, dtype=torch.int32, device=device)
        logits = torch.empty((0, H), dtype=torch.float32, device=device)
        return row_ptr, logits

    g = torch.Generator(device="cpu").manual_seed(seed)
    deg = torch.zeros(N, dtype=torch.int64)

    n_zero = min(int(N * zero_frac), max(0, N - 1))
    perm = torch.randperm(N, generator=g)
    active_nodes = perm[n_zero:]

    rem_edges = E
    if hub_max_deg > 0 and active_nodes.numel() > 16:
        hub_count = min(16, active_nodes.numel() // 4)
        hub_nodes = active_nodes[:hub_count]
        active_nodes = active_nodes[hub_count:]
        hub_degs = torch.linspace(
            hub_max_deg, max(hub_max_deg // 2, 1), steps=hub_count
        ).round().to(torch.int64)
        max_hub_total = max(1, rem_edges // 4)
        if int(hub_degs.sum().item()) > max_hub_total:
            scale = max_hub_total / float(hub_degs.sum().item())
            hub_degs = (hub_degs.float() * scale).clamp_min(1.0).to(torch.int64)
        deg[hub_nodes] = hub_degs
        rem_edges -= int(hub_degs.sum().item())

    n_act = active_nodes.numel()
    if n_act > 0 and rem_edges > 0:
        sigma = 0.75 if hub_max_deg > 0 else 0.45
        w = torch.exp(torch.randn(n_act, generator=g) * sigma).clamp(max=16.0)
        w = w / w.sum()
        alloc = torch.floor(w * rem_edges).to(torch.int64)
        leftover = rem_edges - int(alloc.sum().item())
        if leftover > 0:
            full_add = leftover // n_act
            rem_add = leftover % n_act
            if full_add > 0:
                alloc += full_add
            if rem_add > 0:
                alloc[:rem_add] += 1
        elif leftover < 0:
            order = torch.argsort(alloc, descending=True)
            need = -leftover
            for idx in order.tolist():
                take = min(need, int(alloc[idx].item()))
                alloc[idx] -= take
                need -= take
                if need == 0:
                    break
        deg[active_nodes] = alloc

    assert int(deg.sum().item()) == E
    row_ptr = torch.zeros(N + 1, dtype=torch.int32)
    row_ptr[1:] = torch.cumsum(deg, dim=0, dtype=torch.int32)
    logits = torch.randn((E, H), generator=g, dtype=torch.float32) * 2.0
    return row_ptr.to(device=device), logits.to(device=device)


def ref_eager(row_ptr: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    N = row_ptr.numel() - 1
    E, H = logits.shape
    if N == 0 or E == 0:
        return torch.empty((0, H), dtype=torch.float32, device=logits.device)
    dev = logits.device
    row_idx = torch.searchsorted(
        row_ptr[1:], torch.arange(E, device=dev, dtype=torch.int32), right=True
    ).to(torch.int64)
    idx = row_idx.unsqueeze(1).expand(-1, H)
    row_max = torch.full((N, H), float("-inf"), dtype=torch.float32, device=dev)
    row_max.scatter_reduce_(0, idx, logits, reduce="amax", include_self=True)
    exp_v = torch.exp(logits - row_max[row_idx])
    row_sum = torch.zeros((N, H), dtype=torch.float32, device=dev)
    row_sum.scatter_add_(0, idx, exp_v)
    return exp_v / row_sum[row_idx]


def bench_npu(fn, warmup=8, iters=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    s = torch_npu.npu.Event(enable_timing=True)
    e = torch_npu.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", help="Run single case for msprof")
    args = parser.parse_args()

    dev_cases = [
        ("dev_cora_like",    2708,  13264,  8, 201, 168, 0.02),
        ("dev_reddit_hubs",  16384, 262144, 8, 202, 512, 0.02),
        ("dev_large_h32",    8192,  131072, 32, 203, 256, 0.02),
    ]

    if args.profile:
        name, N, E, H, seed, hub, zf = dev_cases[1]
        rp, lg = make_csr_graph(N, E, H, seed=seed, hub_max_deg=hub, zero_frac=zf)
        for _ in range(3):
            _ = csr_edge_softmax(rp, lg)
        torch.npu.synchronize()
        print(f"Profiled {name}")
        return

    all_ok = True
    speedups = []
    for name, N, E, H, seed, hub, zf in dev_cases:
        rp, lg = make_csr_graph(N, E, H, seed=seed, hub_max_deg=hub, zero_frac=zf)
        ref = ref_eager(rp.clone(), lg.clone())
        out = csr_edge_softmax(rp, lg)
        torch.npu.synchronize()
        finite_ok = bool(torch.isfinite(out).all().item())
        max_diff = (out - ref).abs().max().item() if out.numel() > 0 else 0.0
        ok = finite_ok and torch.allclose(out, ref, atol=1e-4, rtol=1e-4)
        all_ok = all_ok and ok
        t_op = bench_npu(lambda: csr_edge_softmax(rp, lg), warmup=8, iters=30)
        t_eager = bench_npu(lambda: ref_eager(rp, lg), warmup=3, iters=10)
        sp = t_eager / t_op
        speedups.append(sp)
        print(
            f"[DEV] {name:18s} | ok={ok} max_diff={max_diff:.2e} | "
            f"op={t_op:8.2f}us eager={t_eager:9.2f}us | {sp:6.2f}x"
        )
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    print(f"[DEV] Geomean speedup vs Eager: {geomean:.3f}x")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
