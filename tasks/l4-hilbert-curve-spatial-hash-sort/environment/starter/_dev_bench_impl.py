import math, sys, time
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import hilbert_curve_spatial_hash

HBM_PEAK_BPS = 1.6e12
VEC_OPS_PEAK = 9.2e12

def split3_torch(a):
    x = a.to(torch.int64) & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8))  & 0x100F00F00F00F00F
    x = (x | (x << 4))  & 0x10C30C30C30C30C3
    x = (x | (x << 2))  & 0x1249249249249249
    return x

def ref_eager(points, aabb_min, aabb_max, bits=20):
    scale = float(1 << bits)
    max_c = (1 << bits) - 1
    u = ((points - aabb_min) / (aabb_max - aabb_min)).clamp(0.0, 1.0)
    q = torch.floor(u * scale).to(torch.int64).clamp(0, max_c)
    x0 = q[:, 0].clone()
    x1 = q[:, 1].clone()
    x2 = q[:, 2].clone()
    M = 1 << (bits - 1)
    Q = M
    while Q > 1:
        P = Q - 1
        m0 = (x0 & Q).ne(0)
        x0 = torch.where(m0, x0 ^ P, x0)
        m1 = (x1 & Q).ne(0)
        t1 = (x0 ^ x1) & P
        x0 = torch.where(m1, x0 ^ P, x0 ^ t1)
        x1 = torch.where(m1, x1, x1 ^ t1)
        m2 = (x2 & Q).ne(0)
        t2 = (x0 ^ x2) & P
        x0 = torch.where(m2, x0 ^ P, x0 ^ t2)
        x2 = torch.where(m2, x2, x2 ^ t2)
        Q >>= 1
    x1 = x1 ^ x0
    x2 = x2 ^ x1
    t = torch.zeros_like(x0)
    Q = M
    while Q > 1:
        t = torch.where((x2 & Q).ne(0), t ^ (Q - 1), t)
        Q >>= 1
    x0 = x0 ^ t
    x1 = x1 ^ t
    x2 = x2 ^ t
    return ((split3_torch(x0) << 2) | (split3_torch(x1) << 1) | split3_torch(x2)).contiguous()

def make_points(N, bits, seed, dev):
    torch.manual_seed(seed)
    aabb_min = torch.tensor([-10.0, -5.0, 0.0], dtype=torch.float32, device=dev)
    aabb_max = torch.tensor([ 10.0, 15.0, 20.0], dtype=torch.float32, device=dev)
    ints = torch.randint(0, 1 << bits, (N, 3), device=dev, dtype=torch.int64)
    u = (ints.float() + 0.5) / float(1 << bits)
    pts = aabb_min + u * (aabb_max - aabb_min)
    oob = max(1, N // 50)
    pts[:oob // 2] = aabb_min - 1.5
    pts[oob // 2:oob] = aabb_max + 1.5
    return pts.contiguous(), aabb_min, aabb_max

def roofline_us(N, bits):
    bytes_rw = N * (12 + 8) + 24
    ops = N * (bits * 12.0 + 30.0)
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_OPS_PEAK) * 1e6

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
        ("hilbert_n64k_b10",   65536, 10),
        ("hilbert_n131k_b16", 131072, 16),
        ("hilbert_n262k_b20", 262144, 20),
    ]
    sps, haps = [], []
    for idx, (name, N, bits) in enumerate(cases):
        pts, mn, mx = make_points(N, bits, 5000 + idx, dev)
        ref = ref_eager(pts, mn, mx, bits)
        out = hilbert_curve_spatial_hash(pts, mn, mx, bits)
        torch.npu.synchronize()
        assert torch.equal(out, ref), f"Mismatch in {name}"
        t_op = bench_us(lambda: hilbert_curve_spatial_hash(pts, mn, mx, bits))
        t_eg = bench_us(lambda: ref_eager(pts, mn, mx, bits), warmup=2, iters=5)
        roof = roofline_us(N, bits)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"{name:18s} | op={t_op:8.2f} us | eager={t_eg:9.2f} us | sp={sp:6.2f}x | roof={roof:6.2f} us | HAP={hap:5.2f}%")
    print(f"Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.2f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
