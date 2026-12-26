import argparse, math, time, torch, torch_npu
from solution import spconv_submanifold_3d

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def make_lidar_rulebook(N_active, seed, dev="npu:0"):
    g = torch.Generator(device="cpu").manual_seed(seed)
    nbr = torch.full((N_active, 27), -1, dtype=torch.int32)
    nbr[:, 13] = torch.arange(N_active, dtype=torch.int32)
    mask = torch.rand((N_active, 27), generator=g) < 0.28
    mask[:, 13] = False
    rand_nb = torch.randint(0, max(1, N_active), (N_active, 27), generator=g, dtype=torch.int32)
    nbr = torch.where(mask, rand_nb, nbr)
    return nbr.to(dev)

def ref_eager(features, weight, bias, neighbor_idx):
    N, C_in = features.shape
    C_out = weight.size(2)
    out = bias.float().unsqueeze(0).expand(N, C_out).clone()
    ff, wf = features.float(), weight.float()
    for k in range(27):
        nb = neighbor_idx[:, k]
        valid = nb >= 0
        if valid.any():
            gathered = ff[nb[valid].long()]
            out[valid] += gathered @ wf[k]
    return out.to(torch.bfloat16)

def roofline_us(N, C_in, C_out, neighbor_idx):
    total_edges = float((neighbor_idx >= 0).sum().item())
    flops = 2.0 * total_edges * C_in * C_out
    bytes_rw = (N * C_in + 27 * C_in * C_out + N * C_out + C_out) * 2.0 + N * 27 * 4.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        ("lidar_n4k_c64",  4096,  64, 64),
        ("lidar_n8k_c64",  8192,  64, 64),
        ("lidar_n8k_c128", 8192, 128, 64),
    ]
    if args.profile:
        feat = torch.randn(8192, 64, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(27, 64, 64, dtype=torch.bfloat16, device=dev) * 0.1
        b = torch.randn(64, dtype=torch.bfloat16, device=dev) * 0.1
        nbr = make_lidar_rulebook(8192, 3000, dev)
        for _ in range(5): spconv_submanifold_3d(feat, w, b, nbr)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, N, Cin, Cout) in enumerate(cases):
        torch.manual_seed(42 + idx)
        feat = torch.randn(N, Cin, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(27, Cin, Cout, dtype=torch.bfloat16, device=dev) * 0.1
        b = torch.randn(Cout, dtype=torch.bfloat16, device=dev) * 0.1
        nbr = make_lidar_rulebook(N, 3000 + idx, dev)
        ref = ref_eager(feat, w, b, nbr)
        got = spconv_submanifold_3d(feat, w, b, nbr)
        torch.npu.synchronize()
        diff = (got.float() - ref.float()).abs().max().item()
        ok = torch.allclose(got.float(), ref.float(), atol=3e-2, rtol=3e-2)
        t_op = bench_us(lambda: spconv_submanifold_3d(feat, w, b, nbr), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(feat, w, b, nbr), warmup=2, iters=5)
        roof = roofline_us(N, Cin, Cout, nbr)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:18s} | ok={ok} max={diff:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
