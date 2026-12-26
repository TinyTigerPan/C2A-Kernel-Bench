import argparse, math, time, torch, torch_npu
from solution import bessel_cutoff_rbf

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(pos, edge_index, r_cut=5.0, n_rbf=8, p=6):
    src = edge_index[0].long()
    dst = edge_index[1].long()
    diff = pos[dst] - pos[src]
    r = torch.sqrt((diff * diff).sum(dim=-1))
    u = r / r_cut
    mask = r < r_cut
    u_c = torch.where(mask, u, torch.ones_like(u))
    env = (1.0
           - 0.5 * (p + 1) * (p + 2) * (u_c ** p)
           + p * (p + 2) * (u_c ** (p + 1))
           - 0.5 * p * (p + 1) * (u_c ** (p + 2)))
    env = torch.where(mask, env, torch.zeros_like(env))
    n = torch.arange(1, n_rbf + 1, device=pos.device, dtype=torch.float32)
    pref = math.sqrt(2.0 / r_cut)
    arg = u.unsqueeze(-1) * (math.pi * n)
    r_safe = torch.where(r > 1e-7, r, torch.ones_like(r))
    bessel = torch.where(
        (r > 1e-7).unsqueeze(-1),
        pref * torch.sin(arg) / r_safe.unsqueeze(-1),
        pref * (math.pi / r_cut) * n.unsqueeze(0),
    )
    rbf = torch.where(mask.unsqueeze(-1), bessel * env.unsqueeze(-1), torch.zeros_like(bessel))
    return rbf, r

def make_mol_graph(N, E, r_cut, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    box = (N * 12.0) ** (1.0 / 3.0)
    pos = torch.rand((N, 3), generator=g, dtype=torch.float32) * box
    src = torch.randint(0, N, (E,), generator=g, dtype=torch.int32)
    # Mix nearby and random edges so ~70% are inside r_cut and ~30% outside
    offset = torch.randint(1, min(N, 64), (E,), generator=g, dtype=torch.int32)
    dst = (src + offset) % N
    # Place local neighbors within r_cut for first 70% by perturbing coordinates mildly via clustered layout
    # Simpler: cluster atoms into blocks of 64 within sphere of radius r_cut*0.8
    blk = torch.arange(N, dtype=torch.float32) // 64
    centers = torch.rand((int(blk.max().item()) + 1, 3), generator=g, dtype=torch.float32) * box
    pos = centers[blk.long()] + (torch.rand((N, 3), generator=g, dtype=torch.float32) - 0.5) * (r_cut * 1.15)
    edge_index = torch.stack([src, dst], dim=0)
    return pos.to(dev).contiguous(), edge_index.to(dev).contiguous()

def roofline_us(N, E, n_rbf):
    bytes_rw = (N * 3 + E * 2 + E * (n_rbf + 1)) * 4.0
    flops = E * (25.0 + 18.0 * n_rbf)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=8, iters=25):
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
        ("mol_small_e64k_rbf8",  2048,   65536,  5.0,  8, 6),
        ("mol_med_e262k_rbf8",   8192,  262144,  5.0,  8, 6),
        ("mol_large_e1m_rbf16", 32768, 1048576,  6.0, 16, 6),
    ]
    if args.profile:
        pos, ei = make_mol_graph(8192, 262144, 5.0, 42, dev)
        for _ in range(5):
            bessel_cutoff_rbf(pos, ei, 5.0, 8, 6)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, N, E, r_cut, n_rbf, p) in enumerate(cases):
        pos, ei = make_mol_graph(N, E, r_cut, 42 + idx, dev)
        rbf_ref, d_ref = ref_eager(pos, ei, r_cut, n_rbf, p)
        rbf_op, d_op = bessel_cutoff_rbf(pos, ei, r_cut, n_rbf, p)
        torch.npu.synchronize()
        diff_rbf = (rbf_op - rbf_ref).abs().max().item()
        diff_d = (d_op - d_ref).abs().max().item()
        ok = torch.allclose(rbf_op, rbf_ref, atol=1e-4, rtol=1e-4) and torch.allclose(d_op, d_ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: bessel_cutoff_rbf(pos, ei, r_cut, n_rbf, p))
        t_eg = bench_us(lambda: ref_eager(pos, ei, r_cut, n_rbf, p), warmup=5, iters=15)
        roof = roofline_us(N, E, n_rbf)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} rbf={diff_rbf:.2e} d={diff_d:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
