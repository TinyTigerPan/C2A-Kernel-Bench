import argparse, math, time, torch, torch_npu
from solution import hashgrid_encode

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_resolutions(L=16, r_min=16, r_max=512, dev="npu:0"):
    b = math.exp((math.log(r_max) - math.log(r_min)) / max(1, L - 1))
    vals = [int(math.floor(r_min * (b ** l))) for l in range(L)]
    return torch.tensor(vals, dtype=torch.int32, device=dev)

def ref_eager(coords, embeddings, resolutions):
    N = coords.size(0)
    L = resolutions.size(0)
    F = embeddings.size(1)
    T_hash = embeddings.size(0) // L
    mask = T_hash - 1
    out = torch.empty((N, L, F), dtype=torch.float32, device=coords.device)
    for l in range(L):
        scale = float(resolutions[l].item() - 1)
        p = coords * scale
        fl = torch.floor(p)
        idx0 = fl.to(torch.int64)
        frac = p - fl
        tbl = embeddings[l * T_hash:(l + 1) * T_hash]
        acc = torch.zeros((N, F), dtype=torch.float32, device=coords.device)
        for c in range(8):
            dx, dy, dz = c & 1, (c >> 1) & 1, (c >> 2) & 1
            cx = (idx0[:, 0] + dx) & 0xFFFFFFFF
            cy = (idx0[:, 1] + dy) & 0xFFFFFFFF
            cz = (idx0[:, 2] + dz) & 0xFFFFFFFF
            h = ((cx ^ ((cy * 2654435761) & 0xFFFFFFFF) ^ ((cz * 805459861) & 0xFFFFFFFF)) & mask).to(torch.int64)
            wx = frac[:, 0] if dx else (1.0 - frac[:, 0])
            wy = frac[:, 1] if dy else (1.0 - frac[:, 1])
            wz = frac[:, 2] if dz else (1.0 - frac[:, 2])
            w = (wx * wy * wz).unsqueeze(-1)
            acc = acc + w * tbl[h]
        out[:, l, :] = acc
    return out.view(N, L * F)

def roofline_us(N, L, T_hash, F=2):
    # Minimum HBM traffic: read coords + write out + read embeddings table (L2 cached)
    bytes_rw = (N * 3 + N * L * F + min(N * L * 8, L * T_hash) * F) * 4.0
    # ~56 FP32 FLOPs per (point, level) for scale/floor/trilinear 8 corners x 2 features
    flops = N * L * 56.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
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
        ("nerf_n16k_t14",  16384,  16, 16384),
        ("nerf_n65k_t14",  65536,  16, 16384),
        ("nerf_n131k_t16", 131072, 16, 65536),
    ]
    if args.profile:
        coords = torch.rand(65536, 3, dtype=torch.float32, device=dev)
        emb = torch.randn(16 * 16384, 2, dtype=torch.float32, device=dev) * 0.1
        res = make_resolutions(16, 16, 512, dev)
        for _ in range(5): hashgrid_encode(coords, emb, res)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, N, L, T_hash in cases:
        torch.manual_seed(42)
        coords = torch.rand(N, 3, dtype=torch.float32, device=dev)
        emb = torch.randn(L * T_hash, 2, dtype=torch.float32, device=dev) * 0.1
        res = make_resolutions(L, 16, 512, dev)
        ref = ref_eager(coords, emb, res)
        got = hashgrid_encode(coords, emb, res)
        torch.npu.synchronize()
        diff = (got - ref).abs().max().item()
        ok = torch.allclose(got, ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: hashgrid_encode(coords, emb, res), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(coords, emb, res), warmup=2, iters=5)
        roof = roofline_us(N, L, T_hash)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:18s} | ok={ok} max={diff:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
