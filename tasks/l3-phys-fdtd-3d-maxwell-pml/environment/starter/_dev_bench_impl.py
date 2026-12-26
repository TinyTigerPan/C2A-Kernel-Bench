import argparse, math, sys, time, torch, torch_npu
from solution import fdtd_3d_maxwell_pml

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(Ex, Ey, Ez, Hx, Hy, Hz, ca_e, cb_e, da_h, db_h):
    def shift_p1(t, dim):
        idx = torch.arange(t.size(dim), device=t.device)
        idx = torch.clamp(idx + 1, max=t.size(dim) - 1)
        return t.index_select(dim, idx)
    def shift_m1(t, dim):
        idx = torch.arange(t.size(dim), device=t.device)
        idx = torch.clamp(idx - 1, min=0)
        return t.index_select(dim, idx)
    curl_ex = (shift_p1(Ez, 1) - Ez) - (shift_p1(Ey, 0) - Ey)
    curl_ey = (shift_p1(Ex, 0) - Ex) - (shift_p1(Ez, 2) - Ez)
    curl_ez = (shift_p1(Ey, 2) - Ey) - (shift_p1(Ex, 1) - Ex)
    Hx_n = da_h * Hx - db_h * curl_ex
    Hy_n = da_h * Hy - db_h * curl_ey
    Hz_n = da_h * Hz - db_h * curl_ez
    curl_hx = (Hz_n - shift_m1(Hz_n, 1)) - (Hy_n - shift_m1(Hy_n, 0))
    curl_hy = (Hx_n - shift_m1(Hx_n, 0)) - (Hz_n - shift_m1(Hz_n, 2))
    curl_hz = (Hy_n - shift_m1(Hy_n, 2)) - (Hx_n - shift_m1(Hx_n, 1))
    Ex_n = ca_e * Ex + cb_e * curl_hx
    Ey_n = ca_e * Ey + cb_e * curl_hy
    Ez_n = ca_e * Ez + cb_e * curl_hz
    return Ex_n, Ey_n, Ez_n, Hx_n, Hy_n, Hz_n

def make_fields(NZ, NY, NX, seed, dev, zero_bc=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    mk = lambda: (torch.randn((NZ, NY, NX), generator=g) * 0.5).to(dev).contiguous()
    Ex, Ey, Ez, Hx, Hy, Hz = mk(), mk(), mk(), mk(), mk(), mk()
    # 4 distinct bounded spatially varying material + absorbing-layer coefficient fields
    zz, yy, xx = torch.meshgrid(torch.arange(NZ), torch.arange(NY), torch.arange(NX), indexing="ij")
    d_edge = torch.minimum(torch.minimum(zz, NZ - 1 - zz),
             torch.minimum(torch.minimum(yy, NY - 1 - yy), torch.minimum(xx, NX - 1 - xx))).float()
    pml = torch.clamp(1.0 - d_edge / 6.0, min=0.0) ** 2
    z_n = zz.float() / max(NZ - 1, 1)
    y_n = yy.float() / max(NY - 1, 1)
    x_n = xx.float() / max(NX - 1, 1)
    mat_e = torch.sin(math.pi * z_n) * torch.cos(math.pi * x_n)
    mat_h = torch.cos(math.pi * y_n) * torch.sin(math.pi * x_n)
    ca_e = (0.96 - 0.34 * pml + 0.03 * mat_e).clamp(0.10, 1.00).to(dev).contiguous()
    cb_e = (0.48 * (1.0 - 0.28 * pml) + 0.03 * mat_e).clamp(0.05, 0.90).to(dev).contiguous()
    da_h = (0.87 - 0.23 * pml + 0.03 * mat_h).clamp(0.10, 1.00).to(dev).contiguous()
    db_h = (0.36 * (1.0 - 0.19 * pml) + 0.03 * mat_h).clamp(0.05, 0.90).to(dev).contiguous()
    if zero_bc:
        for t in (ca_e, cb_e, da_h, db_h):
            t[0, :, :] = 0; t[-1, :, :] = 0
            t[:, 0, :] = 0; t[:, -1, :] = 0
            t[:, :, 0] = 0; t[:, :, -1] = 0
    return Ex, Ey, Ez, Hx, Hy, Hz, ca_e, cb_e, da_h, db_h

def check_outputs(out, refs):
    if not isinstance(out, (tuple, list)) or len(out) != len(refs):
        return False, float("inf")
    max_diff = 0.0
    for a, b in zip(out, refs):
        if (not isinstance(a, torch.Tensor) or a.shape != b.shape
                or a.dtype != b.dtype or a.device != b.device
                or not torch.isfinite(a).all().item()):
            return False, float("inf")
        d = (a - b).abs().max().item() if a.numel() > 0 else 0.0
        if d > max_diff:
            max_diff = d
        if not torch.allclose(a, b, atol=1e-4, rtol=1e-4):
            return False, max_diff
    return True, max_diff

def roofline_us(NZ, NY, NX):
    cells = NZ * NY * NX
    bytes_rw = cells * 16.0 * 4.0
    flops = cells * 42.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=5, iters=15):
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
        ("fdtd_32x64x64", 32, 64, 64),
        ("fdtd_48x64x64", 48, 64, 64),
        ("fdtd_64x64x64", 64, 64, 64),
    ]
    if args.profile:
        inp = make_fields(48, 64, 64, 42, dev)
        for _ in range(4): fdtd_3d_maxwell_pml(*inp)
        torch.npu.synchronize()
        return

    sps, haps, all_ok = [], [], True
    for idx, (name, NZ, NY, NX) in enumerate(cases):
        inp = make_fields(NZ, NY, NX, 4026 + idx, dev)
        refs = ref_eager(*inp)
        ops = fdtd_3d_maxwell_pml(*inp)
        torch.npu.synchronize()
        ok, diff = check_outputs(ops, refs)
        all_ok = all_ok and ok
        t_op = bench_us(lambda: fdtd_3d_maxwell_pml(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(NZ, NY, NX)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")
    if not all_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
