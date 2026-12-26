import math, sys, time
import numpy as np
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import amr_morton_zorder_prolong

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK = 9.2e12

def split3_torch(a):
    x = a.to(torch.int64) & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8))  & 0x100F00F00F00F00F
    x = (x | (x << 4))  & 0x10C30C30C30C30C3
    x = (x | (x << 2))  & 0x1249249249249249
    return x

def morton3d_torch(x, y, z):
    return split3_torch(x) | (split3_torch(y) << 1) | (split3_torch(z) << 2)

def ref_eager(sorted_codes, coarse_u, query_coords):
    N = sorted_codes.shape[0]
    fx, fy, fz = query_coords[:, 0], query_coords[:, 1], query_coords[:, 2]
    cx, cy, cz = fx >> 1, fy >> 1, fz >> 1
    MAX_C = (1 << 21) - 1

    def lookup(x, y, z):
        valid = (x >= 0) & (x <= MAX_C) & (y >= 0) & (y <= MAX_C) & (z >= 0) & (z <= MAX_C)
        xc = x.clamp(0, MAX_C); yc = y.clamp(0, MAX_C); zc = z.clamp(0, MAX_C)
        keys = morton3d_torch(xc, yc, zc)
        pos = torch.searchsorted(sorted_codes, keys).clamp(max=N - 1)
        found = valid & (sorted_codes[pos] == keys)
        return pos, found

    ic, fc = lookup(cx, cy, cz)
    uc = coarse_u[ic]

    def get_nbr(dx, dy, dz):
        idx, found = lookup(cx + dx, cy + dy, cz + dz)
        return torch.where(found.unsqueeze(-1), coarse_u[idx], uc)

    def minmod(a, b):
        return torch.where((a * b) > 0.0, torch.sign(a) * torch.minimum(a.abs(), b.abs()), torch.zeros_like(a))

    gx = minmod(uc - get_nbr(-1, 0, 0), get_nbr(1, 0, 0) - uc)
    gy = minmod(uc - get_nbr(0, -1, 0), get_nbr(0, 1, 0) - uc)
    gz = minmod(uc - get_nbr(0, 0, -1), get_nbr(0, 0, 1) - uc)
    sx = torch.where((fx & 1).ne(0), 1.0, -1.0).unsqueeze(-1)
    sy = torch.where((fy & 1).ne(0), 1.0, -1.0).unsqueeze(-1)
    sz = torch.where((fz & 1).ne(0), 1.0, -1.0).unsqueeze(-1)
    out = uc + 0.25 * (sx * gx + sy * gy + sz * gz)
    return torch.where(fc.unsqueeze(-1), out, torch.zeros_like(out)).contiguous()

def make_amr_data(N, Q, C, seed, dev):
    rng = np.random.default_rng(seed)
    side = int(math.ceil((N * 1.15) ** (1.0 / 3.0)))
    xs, ys, zs = np.meshgrid(np.arange(side), np.arange(side), np.arange(side), indexing="ij")
    coords = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    keep = rng.choice(len(coords), size=N, replace=False)
    coords = coords[keep]
    c_t = torch.from_numpy(coords).to(torch.int32)
    codes = morton3d_torch(c_t[:, 0], c_t[:, 1], c_t[:, 2])
    order = torch.argsort(codes)
    sorted_codes = codes[order].to(dev).contiguous()
    coords_s = c_t[order]
    torch.manual_seed(seed + 10)
    coarse_u = (torch.randn((N, C), dtype=torch.float32) * 0.5 +
                torch.sin(coords_s[:, 0:1].float() * 0.15) +
                torch.cos(coords_s[:, 1:2].float() * 0.12)).to(dev).contiguous()
    q_parents = torch.randint(0, N, (Q,), generator=torch.Generator().manual_seed(seed + 20))
    q_off = torch.randint(0, 2, (Q, 3), dtype=torch.int32, generator=torch.Generator().manual_seed(seed + 30))
    query_coords = (coords_s[q_parents] * 2 + q_off).to(dev).contiguous()
    return sorted_codes, coarse_u, query_coords

def roofline_us(N, Q, C):
    bytes_rw = N * (8 + C * 4) + Q * (12 + 7 * C * 4 + C * 4)
    flops = Q * (7 * 20.0 + C * 24.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK) * 1e6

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
        ("amr_n16k_q64k_c8",   16384,  65536,  8),
        ("amr_n32k_q131k_c8",  32768, 131072,  8),
        ("amr_n64k_q262k_c16", 65536, 262144, 16),
    ]
    sps, haps = [], []
    for idx, (name, N, Q, C) in enumerate(cases):
        sc, cu, qc = make_amr_data(N, Q, C, 3000 + idx, dev)
        ref = ref_eager(sc, cu, qc)
        out = amr_morton_zorder_prolong(sc, cu, qc)
        torch.npu.synchronize()
        assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), f"Mismatch in {name}: {(out-ref).abs().max()}"
        t_op = bench_us(lambda: amr_morton_zorder_prolong(sc, cu, qc))
        t_eg = bench_us(lambda: ref_eager(sc, cu, qc), warmup=2, iters=5)
        roof = roofline_us(N, Q, C)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"{name:20s} | op={t_op:8.2f} us | eager={t_eg:9.2f} us | sp={sp:6.2f}x | roof={roof:6.2f} us | HAP={hap:5.2f}%")
    print(f"Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.2f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
