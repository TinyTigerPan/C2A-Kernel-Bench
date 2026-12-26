#!/usr/bin/env python3
"""Public dev correctness & latency benchmark for L2 fused_cross_entropy_zloss."""
import argparse
import math
import statistics
import torch
import torch_npu  # noqa: F401
from solution import fused_cross_entropy_zloss

HBM_PEAK_BPS = 1.6e12


def ref_eager(logits, targets, z_loss_weight=1e-4, ignore_index=-100):
    M, V = logits.shape
    if M == 0:
        z = torch.empty((0,), dtype=torch.float32, device=logits.device)
        return z, z.clone()
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    valid = targets != ignore_index
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    tgt_logit = lf.gather(1, safe_t.unsqueeze(1)).squeeze(1)
    loss = (lse - tgt_logit) + z_loss_weight * (lse * lse)
    loss = torch.where(valid, loss, torch.zeros_like(loss))
    lse = torch.where(valid, lse, torch.zeros_like(lse))
    return loss, lse


def make_inputs(M, V, seed, dev, ignore_ratio=0.05):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = (torch.randn(M, V, generator=g) * 2.5).to(torch.bfloat16).to(dev).contiguous()
    targets = torch.randint(0, V, (M,), generator=g, dtype=torch.int64)
    if ignore_ratio > 0 and M > 0:
        m = torch.rand(M, generator=g) < ignore_ratio
        targets[m] = -100
    return logits, targets.to(dev).contiguous()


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
        ("llama32k_m128_v32000", 128,  32000),
        ("gpt64k_m256_v65536",   256,  65536),
        ("llama3_m512_v128256",  512, 128256),
    ]
    if args.profile:
        logits, targets = make_inputs(512, 128256, 300, dev)
        for _ in range(3):
            fused_cross_entropy_zloss(logits, targets, 1e-4, -100)
        torch.npu.synchronize()
        print("Profiled llama3_m512_v128256")
        return

    speedups = []
    for idx, (name, M, V) in enumerate(dev_cases):
        logits, targets = make_inputs(M, V, 300 + idx, dev)
        rloss, rlse = ref_eager(logits, targets, 1e-4, -100)
        oloss, olse = fused_cross_entropy_zloss(logits, targets, 1e-4, -100)
        torch.npu.synchronize()
        d_loss = (oloss - rloss).abs().max().item()
        d_lse = (olse - rlse).abs().max().item()
        ok = torch.allclose(oloss, rloss, atol=1e-3, rtol=1e-3) and torch.allclose(olse, rlse, atol=1e-3, rtol=1e-3)
        assert ok, f"Mismatch on {name}: d_loss={d_loss}, d_lse={d_lse}"
        t_op = bench_npu(lambda: fused_cross_entropy_zloss(logits, targets, 1e-4, -100))
        t_eg = bench_npu(lambda: ref_eager(logits, targets, 1e-4, -100), warmup=5, iters=15)
        sp = t_eg / t_op
        n_bytes = M * V * 2 + M * 16
        roof = (n_bytes / HBM_PEAK_BPS) * 1e6
        hap = min(100.0, roof / t_op * 100.0)
        speedups.append(sp)
        print(f"[DEV] {name:24s} | ok={ok} d_loss={d_loss:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:.2f}x | HAP={hap:.1f}%")
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    print(f"[DEV] Geomean speedup vs Eager: {geomean:.3f}x")


if __name__ == "__main__":
    main()
