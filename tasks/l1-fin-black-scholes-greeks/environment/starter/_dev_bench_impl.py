#!/usr/bin/env python3
"""Public dev correctness & latency benchmark for L1 black_scholes_greeks."""
import argparse
import math
import statistics
import torch
import torch_npu  # noqa: F401
from solution import black_scholes_greeks

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12


def ref_eager(S, K, T, r, sigma):
    sqrtT = torch.sqrt(T)
    vol_sqrtT = sigma * sqrtT
    d1 = (torch.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrtT
    d2 = d1 - vol_sqrtT
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327
    Nd1 = 0.5 * (1.0 + torch.erf(d1 * inv_sqrt2))
    Nd2 = 0.5 * (1.0 + torch.erf(d2 * inv_sqrt2))
    pdf_d1 = torch.exp(-0.5 * d1 * d1) * inv_sqrt2pi
    call = S * Nd1 - K * torch.exp(-r * T) * Nd2
    delta = Nd1
    gamma = pdf_d1 / (S * vol_sqrtT)
    vega = S * pdf_d1 * sqrtT
    return call, delta, gamma, vega


def make_inputs(N, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    S = 20.0 + 180.0 * torch.rand(N, generator=g)
    K = S * (0.7 + 0.6 * torch.rand(N, generator=g))
    T = 0.05 + 4.95 * torch.rand(N, generator=g)
    r = 0.1 * torch.rand(N, generator=g)
    sigma = 0.05 + 0.95 * torch.rand(N, generator=g)
    return tuple(x.to(dev).contiguous() for x in (S, K, T, r, sigma))


def bench_npu(fn, warmup=10, iters=30, trials=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(trials):
        s = torch_npu.npu.Event(enable_timing=True)
        e = torch_npu.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.npu.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="store_true", help="Run single case for msprof")
    args = parser.parse_args()
    dev = torch.device("npu:0")

    dev_cases = [
        ("chain_64k", 65536),
        ("chain_1m", 1048576),
        ("chain_4m", 4194304),
    ]
    if args.profile:
        inp = make_inputs(4194304, 100, dev)
        for _ in range(3):
            black_scholes_greeks(*inp)
        torch.npu.synchronize()
        print("Profiled chain_4m")
        return

    speedups = []
    for idx, (name, N) in enumerate(dev_cases):
        inp = make_inputs(N, 100 + idx, dev)
        ref = ref_eager(*inp)
        out = black_scholes_greeks(*inp)
        torch.npu.synchronize()
        diffs = [(a - b).abs().max().item() for a, b in zip(out, ref)]
        ok = all(torch.allclose(a, b, atol=1e-3, rtol=1e-3) for a, b in zip(out, ref))
        assert ok, f"Mismatch on {name}: max_diffs={diffs}"
        t_op = bench_npu(lambda: black_scholes_greeks(*inp))
        t_eg = bench_npu(lambda: ref_eager(*inp))
        sp = t_eg / t_op
        roof = max(36.0 * N / HBM_PEAK_BPS, 55.0 * N / VEC_FP32_PEAK_FLOPS) * 1e6
        hap = min(100.0, roof / t_op * 100.0)
        speedups.append(sp)
        print(f"[DEV] {name:14s} | ok={ok} max_diff={max(diffs):.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:.2f}x | HAP={hap:.1f}%")
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    print(f"[DEV] Geomean speedup vs Eager: {geomean:.3f}x")


if __name__ == "__main__":
    main()
