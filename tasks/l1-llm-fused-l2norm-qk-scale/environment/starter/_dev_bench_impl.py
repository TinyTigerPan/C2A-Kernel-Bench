import argparse, math, time, torch, torch_npu
from solution import fused_qk_rmsnorm_scale

HBM_PEAK_BPS = 1.6e12

def ref_eager(q, k, q_weight, k_weight, scale, eps=1e-6):
    qf = q.float()
    kf = k.float()
    q_inv = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
    k_inv = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    q_out = (qf * q_inv * (q_weight.float() * scale)).to(torch.bfloat16)
    k_out = (kf * k_inv * k_weight.float()).to(torch.bfloat16)
    return q_out, k_out

def roofline_us(M, Hq, Hk, D):
    bytes_rw = 4.0 * M * (Hq + Hk) * D + 4.0 * D
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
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
    cases = [
        ("decode_m16_q32_k8_d128",    16, 32, 8, 128),
        ("prefill_m512_q64_k8_d128", 512, 64, 8, 128),
        ("prefill_m2048_q32_k8_d128", 2048, 32, 8, 128),
    ]
    if args.profile:
        M, Hq, Hk, D = 2048, 32, 8, 128
        q = torch.randn(M, Hq, D, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(M, Hk, D, dtype=torch.bfloat16, device=dev) * 0.5
        qw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        kw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        sc = 1.0 / math.sqrt(D)
        for _ in range(5): fused_qk_rmsnorm_scale(q, k, qw, kw, sc)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, M, Hq, Hk, D in cases:
        torch.manual_seed(42)
        q = torch.randn(M, Hq, D, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(M, Hk, D, dtype=torch.bfloat16, device=dev) * 0.5
        qw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        kw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        sc = 1.0 / math.sqrt(D)
        qo_ref, ko_ref = ref_eager(q, k, qw, kw, sc)
        qo_op, ko_op = fused_qk_rmsnorm_scale(q, k, qw, kw, sc)
        torch.npu.synchronize()
        dq = (qo_op.float() - qo_ref.float()).abs().max().item()
        dk = (ko_op.float() - ko_ref.float()).abs().max().item()
        ok = (
            torch.allclose(qo_op.float(), qo_ref.float(), atol=2.5e-2, rtol=2.5e-2)
            and torch.allclose(ko_op.float(), ko_ref.float(), atol=2.5e-2, rtol=2.5e-2)
        )
        t_op = bench_us(lambda: fused_qk_rmsnorm_scale(q, k, qw, kw, sc), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(q, k, qw, kw, sc), warmup=5, iters=15)
        roof = roofline_us(M, Hq, Hk, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} dq={dq:.2e} dk={dk:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
