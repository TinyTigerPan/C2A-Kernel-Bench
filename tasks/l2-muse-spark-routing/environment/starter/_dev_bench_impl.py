#!/usr/bin/env python3
"""Public dev correctness & latency benchmark for L2 muse_spark_routing."""
import argparse
import math
import torch
import torch_npu  # noqa: F401
from solution import muse_spark_routing


def ref_fn(logits, bias, multiplier, route_scale, division_eps, is_padding=None):
    score = torch.sigmoid(logits.float() * multiplier)
    key = score + bias.float().unsqueeze(0)
    order = torch.argsort(key, dim=-1, descending=True, stable=True)
    topk_ids = order[:, :8].to(torch.int32)
    sel_score = torch.gather(score, 1, topk_ids.long())
    denom = sel_score.sum(dim=-1, keepdim=True) + division_eps
    topk_weights = sel_score * (route_scale / denom)
    if is_padding is not None:
        mask = is_padding.unsqueeze(-1)
        topk_ids = torch.where(mask, torch.full_like(topk_ids, -1), topk_ids)
        topk_weights = torch.where(mask, torch.zeros_like(topk_weights), topk_weights)
    return topk_weights, topk_ids


def bench_npu(fn, warmup=10, iters=50):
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
        ("decode_1x256", 1, 0.0, 1.0, 2.5, 1e-6),
        ("decode_64x256_pad", 64, 0.25, 1.2, 2.0, 1e-6),
        ("prefill_4096x256_pad", 4096, 0.1, 0.9, 1.8, 1e-6),
    ]
    if args.profile:
        name, t, pr, mul, rs, eps = dev_cases[2]
        logits = torch.randn(t, 256, device="npu:0", dtype=torch.float32) * 2.0
        bias = torch.randn(256, device="npu:0", dtype=torch.float32) * 0.5
        is_pad = torch.rand(t, device="npu:0") < pr
        out_w = torch.empty(t, 8, device="npu:0", dtype=torch.float32)
        out_id = torch.empty(t, 8, device="npu:0", dtype=torch.int32)
        for _ in range(3):
            muse_spark_routing(out_w, out_id, logits, bias, mul, rs, eps, is_pad)
        torch.npu.synchronize()
        print(f"Profiled {name}")
        return

    speedups = []
    for name, t, pr, mul, rs, eps in dev_cases:
        torch.manual_seed(0)
        logits = torch.randn(t, 256, device="npu:0", dtype=torch.float32) * 2.0
        bias = torch.randn(256, device="npu:0", dtype=torch.float32) * 0.5
        is_pad = (torch.rand(t, device="npu:0") < pr) if pr > 0 else None
        out_w = torch.full((t, 8), float("nan"), device="npu:0", dtype=torch.float32)
        out_id = torch.full((t, 8), -999, device="npu:0", dtype=torch.int32)
        muse_spark_routing(out_w, out_id, logits, bias, mul, rs, eps, is_pad)
        torch.npu.synchronize()
        ref_w, ref_id = ref_fn(logits, bias, mul, rs, eps, is_pad)
        id_ok = (out_id == ref_id).all().item()
        w_diff = (out_w - ref_w).abs().max().item()
        t_op = bench_npu(lambda: muse_spark_routing(out_w, out_id, logits, bias, mul, rs, eps, is_pad))
        t_eager = bench_npu(lambda: ref_fn(logits, bias, mul, rs, eps, is_pad))
        sp = t_eager / t_op
        speedups.append(sp)
        print(f"[DEV] {name:24s} | id_ok={id_ok} w_diff={w_diff:.2e} | op={t_op:8.2f}us eager={t_eager:8.2f}us | {sp:.2f}x")
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    print(f"[DEV] Geomean speedup vs Eager: {geomean:.3f}x")


if __name__ == "__main__":
    main()
