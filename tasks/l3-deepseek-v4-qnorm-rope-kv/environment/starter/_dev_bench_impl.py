import argparse, math, time, torch, torch_npu
from solution import deepseek_v4_qnorm_rope_kv

HBM_PEAK_BPS = 1.6e12

def make_cos_sin(max_pos, dev):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, device=dev, dtype=torch.float32) / 32.0))
    t_pos = torch.arange(max_pos, device=dev, dtype=torch.float32)
    freqs = torch.outer(t_pos, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()

def ref_eager(q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache, eps=1e-6, bs=64, apply_q_norm=True):
    qf = q.float()
    if apply_q_norm:
        qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
    cs = cos_sin_cache[position_ids]
    cos = cs[:, :32].unsqueeze(1)
    sin = cs[:, 32:].unsqueeze(1)
    qr = qf[:, :, 448:]
    qe = qr[..., 0::2].clone()
    qo = qr[..., 1::2].clone()
    qf[:, :, 448::2] = qe * cos - qo * sin
    qf[:, :, 449::2] = qe * sin + qo * cos
    q.copy_(qf.to(torch.bfloat16))

    n_ins = slot_mapping.size(0)
    if n_ins > 0:
        kvf = kv[:n_ins].float()
        c_kv = cs[:n_ins, :32]
        s_kv = cs[:n_ins, 32:]
        kr = kvf[:, 448:]
        ke = kr[:, 0::2].clone()
        ko = kr[:, 1::2].clone()
        kvf[:, 448::2] = ke * c_kv - ko * s_kv
        kvf[:, 449::2] = ke * s_kv + ko * c_kv
        kv_b = kvf.to(torch.bfloat16)
        valid = slot_mapping >= 0
        if valid.any():
            k_cache.view(-1, 512)[slot_mapping[valid]] = kv_b[valid]

def roofline_us(N, N_valid, H, apply_q_norm):
    q_dim = 512 if apply_q_norm else 64
    q_bytes = 2.0 * N * H * q_dim * 2.0
    kv_bytes = 2.0 * N_valid * 512 * 2.0
    meta_bytes = N * (64 * 4.0 + 8.0) + N_valid * 8.0
    return ((q_bytes + kv_bytes + meta_bytes) / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=8, iters=25):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    dev = torch.device("npu:0")
    cs = make_cos_sin(4096, dev)
    cases = [
        ("decode_64_H128_bs64_qnorm",    64,   64,   128, 64, True),
        ("prefill_512_H128_bs64_qnorm",  512,  512,  128, 64, True),
        ("prefill_2048_H128_bs64_qnorm", 2048, 2048, 128, 64, True),
    ]
    if args.profile:
        N, H, bs = 512, 128, 64
        num_blocks = (N + bs - 1) // bs + 4
        q = torch.randn(N, H, 512, dtype=torch.bfloat16, device=dev)
        kv = torch.randn(N, 512, dtype=torch.bfloat16, device=dev)
        kc = torch.zeros(num_blocks, bs, 512, dtype=torch.bfloat16, device=dev)
        sm = torch.randperm(num_blocks * bs, device=dev, dtype=torch.int64)[:N]
        pos = torch.randint(0, 4096, (N,), dtype=torch.int64, device=dev)
        for _ in range(5):
            deepseek_v4_qnorm_rope_kv(q, kv, kc, sm, pos, cs, 1e-6, bs, True)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, N, N_ins, H, bs, qn in cases:
        torch.manual_seed(42)
        num_blocks = (N + bs - 1) // bs + 8
        q0 = torch.randn(N, H, 512, dtype=torch.bfloat16, device=dev)
        kv = torch.randn(N, 512, dtype=torch.bfloat16, device=dev)
        kc0 = torch.zeros(num_blocks, bs, 512, dtype=torch.bfloat16, device=dev)
        sm = torch.randperm(num_blocks * bs, device=dev, dtype=torch.int64)[:N_ins]
        pos = torch.randint(0, 4096, (N,), dtype=torch.int64, device=dev)

        q_op, kc_op = q0.clone(), kc0.clone()
        deepseek_v4_qnorm_rope_kv(q_op, kv, kc_op, sm, pos, cs, 1e-6, bs, qn)
        torch.npu.synchronize()
        q_ref, kc_ref = q0.clone(), kc0.clone()
        ref_eager(q_ref, kv, kc_ref, sm, pos, cs, 1e-6, bs, qn)
        dq = (q_op.float() - q_ref.float()).abs().max().item()
        dk = (kc_op.float() - kc_ref.float()).abs().max().item()
        ok = torch.allclose(q_op.float(), q_ref.float(), atol=3.5e-2, rtol=3.5e-2) and torch.allclose(kc_op.float(), kc_ref.float(), atol=3.5e-2, rtol=3.5e-2)

        t_op = bench_us(lambda: deepseek_v4_qnorm_rope_kv(q_op, kv, kc_op, sm, pos, cs, 1e-6, bs, qn))
        t_eg = bench_us(lambda: ref_eager(q_ref, kv, kc_ref, sm, pos, cs, 1e-6, bs, qn), warmup=5, iters=15)
        roof = roofline_us(N, int((sm >= 0).sum().item()), H, qn)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:30s} | ok={ok} q={dq:.2e} kv={dk:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
