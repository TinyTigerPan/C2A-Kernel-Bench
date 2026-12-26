#!/usr/bin/env python3
"""Public dev correctness, latency, and Roofline HAP benchmark for L3 qwen4_exp_hc_up_gate_mix."""
import argparse
import math
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from solution import qwen4_exp_hc_up_gate_mix

PEAK_HBM_BPS = 1.6e12
PEAK_CUBE_FLOPS = 313e12


def ref_fn(lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor) -> torch.Tensor:
    M, R = lowrank.shape
    H = xn.shape[1] // 4
    gate = torch.sigmoid(F.linear(lowrank.float(), w_up.float()))
    out = (gate.view(M, 4, H) * xn.float().view(M, 4, H)).sum(dim=1) * 0.25
    return out.to(torch.bfloat16)


def roofline_us(M: int, H: int, R: int) -> float:
    min_bytes = (M * R + 4 * H * R + M * 4 * H + M * H) * 2
    flops = 2 * M * 4 * H * R
    return max(min_bytes / PEAK_HBM_BPS, flops / PEAK_CUBE_FLOPS) * 1e6


def bench_npu(fn, warmup=10, iters=40):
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
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()

    dev_cases = [
        ("decode_64_H2560_R320", 64, 2560, 320),
        ("prefill_512_H2560_R320", 512, 2560, 320),
        ("prefill_2048_H2560_R320", 2048, 2560, 320),
    ]
    if args.profile:
        name, M, H, R = dev_cases[1]
        lowrank = torch.randn(M, R, device="npu:0", dtype=torch.bfloat16) * 0.5
        xn = torch.randn(M, 4 * H, device="npu:0", dtype=torch.bfloat16) * 0.5
        w_up = torch.randn(4 * H, R, device="npu:0", dtype=torch.bfloat16) * (1.0 / (R ** 0.5))
        out = torch.empty(M, H, device="npu:0", dtype=torch.bfloat16)
        for _ in range(3):
            qwen4_exp_hc_up_gate_mix(out, lowrank, xn, w_up)
        torch.npu.synchronize()
        print(f"Profiled {name}")
        return

    speedups, haps = [], []
    for name, M, H, R in dev_cases:
        torch.manual_seed(0)
        lowrank = torch.randn(M, R, device="npu:0", dtype=torch.bfloat16) * 0.5
        xn = torch.randn(M, 4 * H, device="npu:0", dtype=torch.bfloat16) * 0.5
        w_up = torch.randn(4 * H, R, device="npu:0", dtype=torch.bfloat16) * (1.0 / (R ** 0.5))
        out = torch.full((M, H), float("nan"), device="npu:0", dtype=torch.bfloat16)
        qwen4_exp_hc_up_gate_mix(out, lowrank, xn, w_up)
        torch.npu.synchronize()
        ref = ref_fn(lowrank, xn, w_up)
        diff = (out.float() - ref.float()).abs().max().item()
        ok = torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2)
        t_op = bench_npu(lambda: qwen4_exp_hc_up_gate_mix(out, lowrank, xn, w_up))
        t_eager = bench_npu(lambda: ref_fn(lowrank, xn, w_up))
        t_roof = roofline_us(M, H, R)
        hap = min(1.0, t_roof / t_op)
        sp = t_eager / t_op
        speedups.append(sp)
        haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eager:8.2f}us | {sp:.2f}x | HAP={hap*100:5.1f}% (roof={t_roof:.1f}us)")
    gm_sp = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    gm_hap = math.exp(sum(math.log(max(h, 1e-6)) for h in haps) / len(haps))
    print(f"[DEV] Geomean speedup={gm_sp:.3f}x | Geomean HAP={gm_hap*100:.1f}%")


if __name__ == "__main__":
    main()
