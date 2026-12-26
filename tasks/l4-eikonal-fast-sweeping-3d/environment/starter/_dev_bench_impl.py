import math, time, sys
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import eikonal_redblack_3d

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eikonal(T_init, slowness, n_iters):
    T = T_init.clone()
    NZ, NY, NX = T.shape
    dev = T.device
    zz, yy, xx = torch.meshgrid(
        torch.arange(NZ, device=dev),
        torch.arange(NY, device=dev),
        torch.arange(NX, device=dev),
        indexing="ij",
    )
    parity = (zz + yy + xx) & 1
    big = 1e30
    h = slowness
    for _ in range(n_iters):
        for color in (0, 1):
            tx_l = torch.cat([torch.full((NZ, NY, 1), big, device=dev), T[:, :, :-1]], dim=2)
            tx_r = torch.cat([T[:, :, 1:], torch.full((NZ, NY, 1), big, device=dev)], dim=2)
            tx = torch.minimum(tx_l, tx_r)

            ty_l = torch.cat([torch.full((NZ, 1, NX), big, device=dev), T[:, :-1, :]], dim=1)
            ty_r = torch.cat([T[:, 1:, :], torch.full((NZ, 1, NX), big, device=dev)], dim=1)
            ty = torch.minimum(ty_l, ty_r)

            tz_l = torch.cat([torch.full((1, NY, NX), big, device=dev), T[:-1, :, :]], dim=0)
            tz_r = torch.cat([T[1:, :, :], torch.full((1, NY, NX), big, device=dev)], dim=0)
            tz = torch.minimum(tz_l, tz_r)

            u = torch.minimum(tx, ty); v = torch.maximum(tx, ty)
            a = torch.minimum(u, tz); w = torch.maximum(u, tz)
            b = torch.minimum(v, w); c = torch.maximum(v, w)

            t1 = a + h
            dab = a - b; dbc = b - c; dac = a - c
            disc2 = (2.0 * h * h - dab * dab).clamp(min=0.0)
            t2 = 0.5 * (a + b + torch.sqrt(disc2))
            disc3 = (3.0 * h * h - (dab * dab + dbc * dbc + dac * dac)).clamp(min=0.0)
            t3 = (a + b + c + torch.sqrt(disc3)) / 3.0

            t_cand = torch.where(t1 <= b, t1, torch.where(t2 <= c, t2, t3))
            T = torch.where(parity == color, torch.minimum(T, t_cand), T)
    return T

def roofline_us(NZ, NY, NX, n_iters):
    V = NZ * NY * NX
    # Per half-sweep ideal: read T + slowness (2V*4), write T (V*4) -> 2*n_iters half-sweeps
    # Physical lower bound with multi-iteration temporal blocking: read T_init + slowness, write T_out = 3V*4, or per-sweep 3*V*4*2*n_iters
    bytes_rw = V * 4 * (3.0 * 2.0 * n_iters)
    flops = V * (2.0 * n_iters) * 35.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("eikonal_32x32x32_it8",   32, 32, 32,  8),
        ("eikonal_64x64x64_it8",   64, 64, 64,  8),
        ("eikonal_64x64x64_it16",  64, 64, 64, 16),
    ]
    sps, haps = [], []
    for i, (name, NZ, NY, NX, n_iters) in enumerate(cases):
        torch.manual_seed(4600 + i)
        T_init = torch.full((NZ, NY, NX), 1e6, dtype=torch.float32, device=dev)
        T_init[NZ // 2, NY // 2, NX // 2] = 0.0
        T_init[NZ // 4, NY // 4, NX // 4] = 0.0
        T_init[3 * NZ // 4, 3 * NY // 4, 3 * NX // 4] = 0.0
        slowness = 0.5 + torch.rand((NZ, NY, NX), dtype=torch.float32, device=dev) * 1.5
        ref = ref_eikonal(T_init, slowness, n_iters)
        got = eikonal_redblack_3d(T_init, slowness, n_iters)
        torch.npu.synchronize()
        err = (got - ref).abs().max().item()
        ok = err < 1e-4
        t_op = bench_us(lambda: eikonal_redblack_3d(T_init, slowness, n_iters), 3, 10)
        t_eg = bench_us(lambda: ref_eikonal(T_init, slowness, n_iters), 1, 3)
        roof = roofline_us(NZ, NY, NX, n_iters)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} (err={err:.2e}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
