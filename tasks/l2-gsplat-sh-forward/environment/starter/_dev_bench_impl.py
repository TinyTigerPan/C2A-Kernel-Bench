import argparse, math, time, torch, torch_npu
from solution import gsplat_sh_forward

HBM_PEAK_BPS = 1.6e12
VEC_PEAK_FLOPS = 19.6e12

def ref_eager(dirs, coeffs):
    inorm = torch.rsqrt((dirs * dirs).sum(dim=-1, keepdim=True).clamp(min=1e-12))
    d = dirs * inorm
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    z2 = z * z
    fTmp0B = -1.092548430592079 * z
    fC1 = x * x - y * y
    fS1 = 2.0 * x * y
    fTmp0C = -2.285228997322329 * z2 + 0.4570457994644658
    fTmp1B = 1.445305721320277 * z
    fC2 = x * fC1 - y * fS1
    fS2 = x * fS1 + y * fC1
    basis = torch.stack([
        torch.full_like(x, 0.2820947917738781),
        -0.48860251190292 * y,
        0.48860251190292 * z,
        -0.48860251190292 * x,
        0.5462742152960395 * fS1,
        fTmp0B * y,
        0.9461746957575601 * z2 - 0.3153915652525201,
        fTmp0B * x,
        0.5462742152960395 * fC1,
        -0.5900435899266435 * fS2,
        fTmp1B * fS1,
        fTmp0C * y,
        z * (1.865881662950577 * z2 - 1.119528997770346),
        fTmp0C * x,
        fTmp1B * fC1,
        -0.5900435899266435 * fC2,
    ], dim=-1)
    rgb = (basis.unsqueeze(-1) * coeffs).sum(dim=1) + 0.5
    return rgb.clamp(min=0.0)

def roofline_us(N):
    bytes_rw = N * (3 + 48 + 3) * 4.0
    flops = N * 160.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_PEAK_FLOPS) * 1e6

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
        ("scene_65536",    65536),
        ("scene_262144",  262144),
        ("scene_1048576", 1048576),
    ]
    if args.profile:
        N = 262144
        dirs = torch.randn(N, 3, dtype=torch.float32, device=dev)
        coeffs = torch.randn(N, 16, 3, dtype=torch.float32, device=dev) * 0.2
        for _ in range(5): gsplat_sh_forward(dirs, coeffs)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, N in cases:
        torch.manual_seed(42)
        dirs = torch.randn(N, 3, dtype=torch.float32, device=dev)
        coeffs = torch.randn(N, 16, 3, dtype=torch.float32, device=dev) * 0.2
        ref = ref_eager(dirs, coeffs)
        got = gsplat_sh_forward(dirs, coeffs)
        torch.npu.synchronize()
        diff = (got - ref).abs().max().item()
        ok = torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: gsplat_sh_forward(dirs, coeffs), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(dirs, coeffs), warmup=5, iters=15)
        roof = roofline_us(N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:18s} | ok={ok} max={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
