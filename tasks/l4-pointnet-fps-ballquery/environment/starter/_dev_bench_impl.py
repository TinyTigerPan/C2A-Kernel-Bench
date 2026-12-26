import argparse, math, time, torch, torch_npu
from solution import pointnet_fps_ballquery

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(xyz, n_sample, radius, max_nbr):
    B, N, _ = xyz.shape
    dev = xyz.device
    centroids = torch.zeros((B, n_sample), dtype=torch.int32, device=dev)
    min_dist = torch.full((B, N), float("inf"), dtype=torch.float32, device=dev)
    batch_idx = torch.arange(B, device=dev)
    farthest = torch.zeros(B, dtype=torch.long, device=dev)
    for s in range(n_sample):
        centroids[:, s] = farthest.to(torch.int32)
        c_xyz = xyz[batch_idx, farthest, :].unsqueeze(1)
        d2 = ((xyz - c_xyz) ** 2).sum(dim=-1)
        min_dist = torch.minimum(min_dist, d2)
        if s + 1 < n_sample:
            farthest = torch.argmax(min_dist, dim=-1)
    c_coords = xyz.gather(1, centroids.long().unsqueeze(-1).expand(B, n_sample, 3))
    diff = xyz.unsqueeze(1) - c_coords.unsqueeze(2)
    d2_all = (diff * diff).sum(dim=-1)
    in_ball = d2_all < (radius * radius)
    j_idx = torch.arange(N, dtype=torch.int32, device=dev).view(1, 1, N).expand(B, n_sample, N)
    sentinel = torch.full_like(j_idx, N)
    masked = torch.where(in_ball, j_idx, sentinel)
    k_take = min(N, max_nbr)
    sorted_idx = masked.sort(dim=-1).values[:, :, :k_take]
    if k_take < max_nbr:
        pad = torch.full((B, n_sample, max_nbr - k_take), N, dtype=sorted_idx.dtype, device=dev)
        sorted_idx = torch.cat([sorted_idx, pad], dim=-1)
    first_idx = sorted_idx[:, :, :1].expand(B, n_sample, max_nbr)
    ball_idx = torch.where(sorted_idx < N, sorted_idx, first_idx).to(torch.int32)
    return centroids, ball_idx

def roofline_us(B, N, M, K):
    bytes_rw = (B * N * 3 + B * M + B * M * K) * 4.0
    # Lower-bound FLOPs: exact FPS 9*B*M*N + ball-query scan (~4*B*M*N average with early exit)
    flops = B * M * N * 13.0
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
        ("pc_b4_n1024_s128_k16", 4, 1024, 128, 0.35, 16),
        ("pc_b8_n2048_s256_k32", 8, 2048, 256, 0.30, 32),
        ("pc_b4_n4096_s512_k32", 4, 4096, 512, 0.25, 32),
    ]
    if args.profile:
        xyz = torch.randn(4, 4096, 3, dtype=torch.float32, device=dev) * 0.5
        for _ in range(5): pointnet_fps_ballquery(xyz, 512, 0.25, 32)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, N, M, rad, K) in enumerate(cases):
        torch.manual_seed(42 + idx)
        xyz = torch.randn(B, N, 3, dtype=torch.float32, device=dev) * 0.5
        ref_c, ref_b = ref_eager(xyz, M, rad, K)
        got_c, got_b = pointnet_fps_ballquery(xyz, M, rad, K)
        torch.npu.synchronize()
        ok = torch.equal(got_c, ref_c) and torch.equal(got_b, ref_b)
        t_op = bench_us(lambda: pointnet_fps_ballquery(xyz, M, rad, K), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(xyz, M, rad, K), warmup=2, iters=5)
        roof = roofline_us(B, N, M, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | exact={ok} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
