import argparse, math, time, torch, torch_npu
from solution import dit_adaln_modulate

HBM_PEAK_BPS = 1.6e12

def ref_eager(x, residual, gate_msa, scale, shift, eps=1e-6):
    res_f = residual.float() + gate_msa.float().unsqueeze(1) * x.float()
    mean = res_f.mean(dim=-1, keepdim=True)
    var = (res_f - mean).pow(2).mean(dim=-1, keepdim=True)
    x_hat = (res_f - mean) * torch.rsqrt(var + eps)
    mod = x_hat * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
    return mod.to(torch.bfloat16), res_f.to(torch.bfloat16)

def roofline_us(B, S, D):
    bytes_rw = (4 * B * S * D + 3 * B * D) * 2.0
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
        ("flux_b1_s4096_d3072",   1,  4096, 3072),
        ("wan21_b1_s16384_d3072", 1, 16384, 3072),
        ("dit_xl_b4_s2048_d4096", 4,  2048, 4096),
    ]
    if args.profile:
        B, S, D = 1, 4096, 3072
        x = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        r = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        g = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sc = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sh = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        for _ in range(5): dit_adaln_modulate(x, r, g, sc, sh)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, S, D in cases:
        torch.manual_seed(42)
        x = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        r = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        g = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sc = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sh = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2

        m_ref, r_ref = ref_eager(x, r, g, sc, sh)
        m_op, r_op = dit_adaln_modulate(x, r, g, sc, sh)
        torch.npu.synchronize()

        dm = (m_op.float() - m_ref.float()).abs().max().item()
        dr = (r_op.float() - r_ref.float()).abs().max().item()
        ok = torch.allclose(m_op.float(), m_ref.float(), atol=2.5e-2, rtol=2.5e-2) and              torch.allclose(r_op.float(), r_ref.float(), atol=2.5e-2, rtol=2.5e-2)

        t_op = bench_us(lambda: dit_adaln_modulate(x, r, g, sc, sh), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(x, r, g, sc, sh), warmup=5, iters=15)
        roof = roofline_us(B, S, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} dm={dm:.2e} dr={dr:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
