#!/usr/bin/env python3
"""Public dev correctness & latency benchmark for L2 paged_kv_cache_int8_write."""
import argparse
import math
import statistics
import torch
import torch_npu  # noqa: F401
from solution import paged_kv_cache_int8_write

HBM_PEAK_BPS = 1.6e12


def ref_eager(key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping):
    block_size = k_cache.shape[1]
    valid = slot_mapping >= 0
    if valid.any():
        v_slots = slot_mapping[valid]
        blk = v_slots // block_size
        off = v_slots % block_size
        kf = key[valid].float()
        vf = value[valid].float()
        ksc = kf.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        vsc = vf.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
        kq = torch.round(kf / ksc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        vq = torch.round(vf / vsc.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
        k_cache[blk, off] = kq
        v_cache[blk, off] = vq
        k_scale[blk, off] = ksc
        v_scale[blk, off] = vsc
    return k_cache, v_cache, k_scale, v_scale


def make_inputs(T, Hk, D, BlockSize, NumBlocks, seed, dev, mask_ratio=0.05):
    g = torch.Generator(device="cpu").manual_seed(seed)
    key = (torch.randn(T, Hk, D, generator=g) * 2.0).to(torch.bfloat16).to(dev).contiguous()
    value = (torch.randn(T, Hk, D, generator=g) * 2.0).to(torch.bfloat16).to(dev).contiguous()
    total_slots = NumBlocks * BlockSize
    perm = torch.randperm(total_slots, generator=g)[:T].to(torch.int64)
    if mask_ratio > 0 and T > 0:
        m = torch.rand(T, generator=g) < mask_ratio
        perm[m] = -1
    slot_mapping = perm.to(dev).contiguous()
    k_cache = torch.full((NumBlocks, BlockSize, Hk, D), 42, dtype=torch.int8, device=dev)
    v_cache = torch.full((NumBlocks, BlockSize, Hk, D), -42, dtype=torch.int8, device=dev)
    k_scale = torch.full((NumBlocks, BlockSize, Hk), 3.14, dtype=torch.float32, device=dev)
    v_scale = torch.full((NumBlocks, BlockSize, Hk), 2.71, dtype=torch.float32, device=dev)
    return key, value, k_cache, v_cache, k_scale, v_scale, slot_mapping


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
        ("decode_t32_h8_d128",    32,   8, 128, 16,  64),
        ("prefill_t1024_h8_d128", 1024, 8, 128, 16, 128),
        ("prefill_t4096_h8_d128", 4096, 8, 128, 16, 320),
    ]
    if args.profile:
        inp = make_inputs(4096, 8, 128, 16, 320, 200, dev)
        for _ in range(3):
            paged_kv_cache_int8_write(*inp)
        torch.npu.synchronize()
        print("Profiled prefill_t4096_h8_d128")
        return

    speedups = []
    for idx, (name, T, Hk, D, BS, NB) in enumerate(dev_cases):
        key, val, kc, vc, ks, vs, sm = make_inputs(T, Hk, D, BS, NB, 200 + idx, dev)
        kc_r, vc_r, ks_r, vs_r = kc.clone(), vc.clone(), ks.clone(), vs.clone()
        paged_kv_cache_int8_write(key, val, kc, vc, ks, vs, sm)
        torch.npu.synchronize()
        ref_eager(key, val, kc_r, vc_r, ks_r, vs_r, sm)
        sc_ok = torch.allclose(ks, ks_r, atol=1e-5, rtol=1e-4) and torch.allclose(vs, vs_r, atol=1e-5, rtol=1e-4)
        q_diff = max((kc.int() - kc_r.int()).abs().max().item(), (vc.int() - vc_r.int()).abs().max().item())
        assert sc_ok and q_diff <= 1, f"Mismatch on {name}: sc_ok={sc_ok}, q_diff={q_diff}"
        t_op = bench_npu(lambda: paged_kv_cache_int8_write(key, val, kc, vc, ks, vs, sm))
        t_eg = bench_npu(lambda: ref_eager(key, val, kc_r, vc_r, ks_r, vs_r, sm))
        sp = t_eg / t_op
        # Bytes: read K,V (2*T*Hk*D*2) + slot_mapping (T*8) + write K,V int8 (2*T*Hk*D*1) + K,V scales (2*T*Hk*4)
        n_bytes = T * (Hk * D * 6 + Hk * 8 + 8)
        roof = (n_bytes / HBM_PEAK_BPS) * 1e6
        hap = min(100.0, roof / t_op * 100.0)
        speedups.append(sp)
        print(f"[DEV] {name:24s} | ok=True q_diff={q_diff} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:.2f}x | HAP={hap:.1f}%")
    geomean = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    print(f"[DEV] Geomean speedup vs Eager: {geomean:.3f}x")


if __name__ == "__main__":
    main()
