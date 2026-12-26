#!/usr/bin/env python3
"""Public dev correctness & latency benchmark for L1 muse_spark_mul_tanh_soft_cap."""
import argparse
import math
import torch
import torch_npu  # noqa: F401
from solution import muse_spark_mul_tanh_soft_cap


def ref_fn(x: torch.Tensor, multiplier: float, soft_cap_temp: float) -> torch.Tensor:
    return soft_cap_temp * torch.tanh(x.float() * multiplier / soft_cap_temp)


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
        ("decode_1x152064_bf16", (1, 152064), torch.bfloat16, 1.25, 30.0),
        ("prefill_256x152064_bf16", (256, 152064), torch.bfloat16, 0.8, 50.0),
        ("prefill_512x128256_fp16", (512, 128256), torch.float16, 1.5, 20.0),
    ]
    if args.profile:
        name, shape, dt, mul, cap = dev_cases[1]
        x = torch.randn(*shape, device="npu:0", dtype=dt) * 10.0
        out = torch.empty(shape, device="npu:0", dtype=torch.float32)
        for _ in range(3):
            muse_spark_mul_tanh_soft_cap(out, x, mul, cap)
        torch.npu.synchronize()
        print(f"Profiled {name}")
        return

    speedups = []
    for name, shape, dt, mul, cap in dev_cases:
        torch.manual_seed(0)
        x = torch.randn(*shape, device="npu:0", dtype=dt) * 10.0
        out = torch.full(shape, float("nan"), device="npu:0", dtype=torch.float32)
        muse_spark_mul_tanh_soft_cap(out, x, mul, cap)
        torch.npu.synchronize()
        ref = ref_fn(x, mul, cap)
        max_diff = (out - ref).abs().max().item()
        ok = torch.allclose(out, ref, atol=1e-3, rtol=1e-3)
        t_op = bench_npu(lambda: muse_spark_mul_tanh_soft_cap(out, x, mul, cap))
        t_eager = bench_npu(lambda: ref_fn(x, mul, cap))
        sp = t_eager / t_op
        speedups.append(sp)
        print(f"[DEV] {name:26s} | ok={ok} max_diff={max_diff:.2e} | op={t_op:8.2f}us eager={t_eager:8.2f}us | {sp:.2f}x")
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    print(f"[DEV] Geomean speedup vs Eager: {geomean:.3f}x")


if __name__ == "__main__":
    main()
