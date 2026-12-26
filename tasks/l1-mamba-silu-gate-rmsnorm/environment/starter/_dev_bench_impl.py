import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import mamba_silu_gate_rmsnorm

HBM_PEAK_BPS = 1.6e12

def ref_eager(x, z, w, group_size, norm_before_gate=True, eps=1e-6):
    M, N = x.shape
    ng = N // group_size
    xf = x.float().view(M, ng, group_size)
    zf = z.float().view(M, ng, group_size)
    wf = w.float().view(1, ng, group_size)
    g = F.silu(zf)
    if norm_before_gate:
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (xf * rstd) * wf * g
    else:
        xg = xf * g
        rstd = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (xg * rstd) * wf
    return y.view(M, N).to(torch.bfloat16)

def roofline_us(M, N):
    # Read x, z, weight; write out (all BF16 = 2 B)
    elems = 3 * M * N + N
    return (elems * 2.0 / HBM_PEAK_BPS) * 1e6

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
        ("decode_64_N4096_G128_nbg1",    64,   4096, 128, True),
        ("prefill_512_N4096_G512_nbg0",  512,  4096, 512, False),
        ("prefill_2048_N4096_G128_nbg1", 2048, 4096, 128, True),
    ]
    if args.profile:
        M, N, G, nbg = 2048, 4096, 128, True
        x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        z = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        w = torch.randn(N, dtype=torch.bfloat16, device=dev)
        out = torch.empty_like(x)
        for _ in range(5):
            mamba_silu_gate_rmsnorm(x, z, w, out, G, nbg, 1e-6)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, M, N, G, nbg in cases:
        torch.manual_seed(42)
        x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        z = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        w = torch.randn(N, dtype=torch.bfloat16, device=dev)
        out = torch.empty_like(x)
        mamba_silu_gate_rmsnorm(x, z, w, out, G, nbg, 1e-6)
        torch.npu.synchronize()
        ref = ref_eager(x, z, w, G, nbg, 1e-6)
        diff = (out.float() - ref.float()).abs().max().item()
        ok = torch.allclose(out.float(), ref.float(), atol=3.5e-2, rtol=3.5e-2)
        t_op = bench_us(lambda: mamba_silu_gate_rmsnorm(x, z, w, out, G, nbg, 1e-6))
        t_eg = bench_us(lambda: ref_eager(x, z, w, G, nbg, 1e-6), warmup=6, iters=20)
        roof = roofline_us(M, N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:30s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
