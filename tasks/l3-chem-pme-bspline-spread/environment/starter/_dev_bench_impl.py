import argparse, math, time
import torch, torch_npu
from solution import pme_bspline_spread

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_pme(M, Ng, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    coords = torch.rand((M, 3), generator=g, dtype=torch.float32) * float(Ng)
    charges = torch.randn((M,), generator=g, dtype=torch.float32) * 0.5
    return coords.to(dev).contiguous(), charges.to(dev).contiguous()

def ref_eager(coords, charges, grid_size=32):
    M = coords.shape[0]
    Ng = int(grid_size)
    grid = torch.zeros((Ng * Ng * Ng,), dtype=torch.float32, device=coords.device)
    if M == 0:
        return grid.view(Ng, Ng, Ng)
    fl = torch.floor(coords)
    u = coords - fl
    i0 = fl.long().remainder(Ng)
    u2 = u * u
    u3 = u2 * u
    om = 1.0 - u
    inv6 = 1.0 / 6.0
    w = torch.stack([
        (om * om * om) * inv6,
        (3.0 * u3 - 6.0 * u2 + 4.0) * inv6,
        (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) * inv6,
        u3 * inv6,
    ], dim=-1)
    offs = torch.arange(4, device=coords.device, dtype=torch.long)
    ix = (i0[:, 0:1] + offs.unsqueeze(0)).remainder(Ng)
    iy = (i0[:, 1:2] + offs.unsqueeze(0)).remainder(Ng)
    iz = (i0[:, 2:3] + offs.unsqueeze(0)).remainder(Ng)
    w3d = (charges.view(M, 1, 1, 1) * w[:, 0, :].view(M, 4, 1, 1) * w[:, 1, :].view(M, 1, 4, 1) * w[:, 2, :].view(M, 1, 1, 4)).reshape(-1)
    idx = (ix.view(M, 4, 1, 1) * (Ng * Ng) + iy.view(M, 1, 4, 1) * Ng + iz.view(M, 1, 1, 4)).reshape(-1)
    grid.scatter_add_(0, idx, w3d)
    return grid.view(Ng, Ng, Ng)

def roofline_us(M, Ng):
    bytes_rw = (M * 4.0 + Ng * Ng * Ng) * 4.0
    flops = M * 240.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=15):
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
        ("pme_water_8k_g32",  8192, 32),
        ("pme_prot_32k_g32", 32768, 32),
        ("pme_solv_32k_g64", 32768, 64),
    ]
    if args.profile:
        c, q = make_pme(32768, 64, 42, dev)
        for _ in range(5): pme_bspline_spread(c, q, 64)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, M, Ng) in enumerate(cases):
        c, q = make_pme(M, Ng, 42 + idx, dev)
        ref = ref_eager(c, q, Ng)
        op = pme_bspline_spread(c, q, Ng)
        torch.npu.synchronize()
        err = (op - ref).abs().max().item()
        ok = torch.allclose(op, ref, atol=2e-3, rtol=2e-3)
        t_op = bench_us(lambda: pme_bspline_spread(c, q, Ng))
        t_eg = bench_us(lambda: ref_eager(c, q, Ng), warmup=3, iters=10)
        roof = roofline_us(M, Ng)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} err={err:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
