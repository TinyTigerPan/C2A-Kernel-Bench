import argparse, math, time, torch, torch_npu
from solution import lj_coulomb_force

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(pos, charges, sigma, epsilon, nbr_idx, box, rcut=1.0, k_rf=0.483, c_rf=1.483, coulomb_const=138.935456):
    N, M = nbr_idx.shape
    if N == 0:
        return torch.empty((0, 3), dtype=torch.float32, device=pos.device), torch.empty((0,), dtype=torch.float32, device=pos.device)
    valid = nbr_idx >= 0
    idx_safe = nbr_idx.clamp(min=0).long()
    diff = pos.unsqueeze(1) - pos[idx_safe]  # [N, M, 3]
    diff = diff - box.view(1, 1, 3) * torch.round(diff / box.view(1, 1, 3))
    r2 = (diff * diff).sum(dim=-1)  # [N, M]
    in_cut = valid & (r2 < (rcut * rcut)) & (r2 > 1e-12)
    r2_safe = torch.where(in_cut, r2, torch.ones_like(r2))
    inv_r = torch.rsqrt(r2_safe)
    inv_r2 = inv_r * inv_r

    sig_ij = 0.5 * (sigma.unsqueeze(1) + sigma[idx_safe])
    eps_ij = torch.sqrt(epsilon.unsqueeze(1) * epsilon[idx_safe])
    sr2 = (sig_ij * sig_ij) * inv_r2
    sr6 = sr2 * sr2 * sr2
    sr12 = sr6 * sr6
    u_lj = 4.0 * eps_ij * (sr12 - sr6)
    f_lj = 24.0 * eps_ij * (2.0 * sr12 - sr6) * inv_r2

    qq = coulomb_const * charges.unsqueeze(1) * charges[idx_safe]
    u_coul = qq * (inv_r + k_rf * r2_safe - c_rf)
    f_coul = qq * (inv_r * inv_r2 - 2.0 * k_rf)

    m_f = in_cut.float()
    u_tot = (u_lj + u_coul) * m_f
    f_tot = (f_lj + f_coul) * m_f
    forces = (f_tot.unsqueeze(-1) * diff).sum(dim=1)
    energy = 0.5 * u_tot.sum(dim=1)
    return forces, energy

def make_md_system(N, max_nbr, rcut, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    if N == 0:
        return (
            torch.zeros((0, 3), device=dev), torch.zeros((0,), device=dev),
            torch.zeros((0,), device=dev), torch.zeros((0,), device=dev),
            torch.zeros((0, max_nbr), dtype=torch.int32, device=dev),
            torch.tensor([4.0, 4.0, 4.0], dtype=torch.float32, device=dev),
        )
    # Place atoms on a jittered cubic lattice with spacing 0.34 nm (liquid water density!)
    side = int(math.ceil(N ** (1.0 / 3.0)))
    spacing = 0.34
    L = side * spacing
    ids = torch.arange(N)
    gx = (ids % side).float()
    gy = ((ids // side) % side).float()
    gz = (ids // (side * side)).float()
    jitter = (torch.rand((N, 3), generator=g) - 0.5) * 0.04
    pos = (torch.stack([gx, gy, gz], dim=-1) + 0.5) * spacing + jitter
    pos = pos % L
    charges = (torch.rand((N,), generator=g) - 0.5) * 1.2
    charges = charges - charges.mean()
    sigma = torch.rand((N,), generator=g) * 0.08 + 0.28  # 0.28..0.36 nm
    epsilon = torch.rand((N,), generator=g) * 0.6 + 0.2  # 0.2..0.8 kJ/mol
    # Build deterministic neighbor list of nearby lattice indices + ~15% -1 padding
    nbr = torch.full((N, max_nbr), -1, dtype=torch.int32)
    offs = []
    for dz in (-2, -1, 0, 1, 2):
        for dy in (-2, -1, 0, 1, 2):
            for dx in (-2, -1, 0, 1, 2):
                if dx == 0 and dy == 0 and dz == 0:
                    continue
                offs.append((dx, dy, dz))
    # Add extra shell if max_nbr > 124
    for dz in (-3, 3):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                offs.append((dx, dy, dz))
    k_fill = min(max_nbr, len(offs), max(0, N - 1))
    gx_i = (ids % side)
    gy_i = ((ids // side) % side)
    gz_i = (ids // (side * side))
    for m in range(k_fill):
        odx, ody, odz = offs[m]
        nx = (gx_i + odx) % side
        ny = (gy_i + ody) % side
        nz = (gz_i + odz) % side
        cand = nx + ny * side + nz * side * side
        valid = (cand < N) & (cand != ids)
        nbr[:, m] = torch.where(valid, cand.to(torch.int32), torch.full_like(cand, -1, dtype=torch.int32))
    box = torch.tensor([L, L, L], dtype=torch.float32)
    return (
        pos.to(dev).contiguous(), charges.to(dev).contiguous(),
        sigma.to(dev).contiguous(), epsilon.to(dev).contiguous(),
        nbr.to(dev).contiguous(), box.to(dev).contiguous(),
    )

def roofline_us(N, max_nbr):
    bytes_rw = (N * 6 + N * max_nbr + N * 4) * 4.0
    flops = N * max_nbr * 46.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=6, iters=20):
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
        ("md_water_4k_nbr64",   4096,  64),
        ("md_prot_8k_nbr96",    8192,  96),
        ("md_solv_16k_nbr128", 16384, 128),
    ]
    if args.profile:
        pos, q, sig, eps, nbr, box = make_md_system(8192, 96, 1.0, 42, dev)
        for _ in range(5):
            lj_coulomb_force(pos, q, sig, eps, nbr, box)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, N, M) in enumerate(cases):
        pos, q, sig, eps, nbr, box = make_md_system(N, M, 1.0, 42 + idx, dev)
        f_ref, e_ref = ref_eager(pos, q, sig, eps, nbr, box)
        f_op, e_op = lj_coulomb_force(pos, q, sig, eps, nbr, box)
        torch.npu.synchronize()
        df = (f_op - f_ref).abs().max().item()
        de = (e_op - e_ref).abs().max().item()
        ok = torch.allclose(f_op, f_ref, atol=2e-2, rtol=2e-3) and torch.allclose(e_op, e_ref, atol=5e-3, rtol=2e-3)
        t_op = bench_us(lambda: lj_coulomb_force(pos, q, sig, eps, nbr, box))
        t_eg = bench_us(lambda: ref_eager(pos, q, sig, eps, nbr, box), warmup=4, iters=12)
        roof = roofline_us(N, M)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} df={df:.2e} de={de:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
