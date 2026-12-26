import argparse, math, time
import torch, torch_npu
from solution import sph_fluid_wendland_c2

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_sph_inputs(N, K, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    h, rho0, c0, gamma_eos, alpha_visc = 0.25, 1000.0, 20.0, 7.0, 0.05
    side = max(2, int(round(max(N, 1) ** (1.0 / 3.0))))
    spacing = 0.14
    idx = torch.arange(N)
    gx = (idx % side).float()
    gy = ((idx // side) % side).float()
    gz = (idx // (side * side)).float()
    pos_cpu = torch.stack([gx, gy, gz], dim=-1) * spacing + torch.randn((N, 3), generator=g) * 0.02
    vel_cpu = torch.randn((N, 3), generator=g) * 1.5
    mass_cpu = torch.full((N,), rho0 * (spacing ** 3), dtype=torch.float32) * (0.95 + 0.1 * torch.rand((N,), generator=g))
    nbr_cpu = torch.full((N, K), -1, dtype=torch.int32)
    if N > 1:
        offsets = []
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0 and dz == 0: continue
                    offsets.append(dz * side * side + dy * side + dx)
        for dz in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                for dx in (-2, -1, 0, 1, 2):
                    if abs(dx) <= 1 and abs(dy) <= 1 and abs(dz) <= 1: continue
                    offsets.append(dz * side * side + dy * side + dx)
        offsets = offsets[:K]
        for k, off in enumerate(offsets):
            cand = idx + off
            valid = (cand >= 0) & (cand < N)
            nbr_cpu[:, k] = torch.where(valid, cand.to(torch.int32), torch.tensor(-1, dtype=torch.int32))
        drop = torch.rand((N, K), generator=g) < 0.1
        nbr_cpu = torch.where(drop, torch.tensor(-1, dtype=torch.int32), nbr_cpu)
    return (
        pos_cpu.to(dev).contiguous(), vel_cpu.to(dev).contiguous(),
        mass_cpu.to(dev).contiguous(), nbr_cpu.to(dev).contiguous(),
        h, rho0, c0, gamma_eos, alpha_visc,
    )

def ref_eager(pos, vel, mass, nbr_idx, h, rho0, c0, gamma_eos, alpha_visc):
    N = pos.shape[0]
    if N == 0:
        return (
            torch.empty((0,), dtype=torch.float32, device=pos.device),
            torch.empty((0, 3), dtype=torch.float32, device=pos.device),
        )
    alpha_d = 21.0 / (16.0 * math.pi * (h ** 3))
    inv_h = 1.0 / h
    grad_coeff = -5.0 * alpha_d * inv_h * inv_h
    eps_r2 = 0.01 * h * h
    self_idx = torch.arange(N, device=pos.device, dtype=torch.int32).unsqueeze(1)
    valid = (nbr_idx >= 0) & (nbr_idx != self_idx)
    safe_j = nbr_idx.clamp(min=0).long()
    dr = pos.unsqueeze(1) - pos[safe_j]
    r2 = (dr * dr).sum(dim=-1)
    r = torch.sqrt(r2)
    q = r * inv_h
    in_cut = valid & (q < 2.0)
    t = (1.0 - 0.5 * q).clamp(min=0.0)
    w = alpha_d * (t ** 4) * (2.0 * q + 1.0)
    m_j = mass[safe_j]
    rho = mass * alpha_d + (torch.where(in_cut, m_j * w, torch.zeros_like(w))).sum(dim=-1)
    ratio = (rho / rho0).clamp(min=1e-6)
    B_eos = (rho0 * c0 * c0) / gamma_eos
    P = B_eos * (torch.exp(gamma_eos * torch.log(ratio)) - 1.0)
    pr2 = P / (rho * rho)
    dv = vel.unsqueeze(1) - vel[safe_j]
    vdotr = (dv * dr).sum(dim=-1)
    mu_ij = (h * vdotr) / (r2 + eps_r2)
    rho_bar = 0.5 * (rho.unsqueeze(1) + rho[safe_j])
    pi_ij = torch.where(vdotr < 0.0, (-alpha_visc * c0 * mu_ij) / rho_bar, torch.zeros_like(vdotr))
    gfac = grad_coeff * (t ** 3)
    f = -m_j * (pr2.unsqueeze(1) + pr2[safe_j] + pi_ij) * gfac
    f = torch.where(in_cut, f, torch.zeros_like(f))
    accel = (f.unsqueeze(-1) * dr).sum(dim=1)
    return rho, accel

def roofline_us(N, K):
    bytes_rw = (N * (3 + 3 + 1 + K + 1 + 3 + 2)) * 4.0
    flops = N * (K * 48.0 + 16.0)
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
        ("sph_n4k_k32",   4096, 32),
        ("sph_n8k_k32",   8192, 32),
        ("sph_n16k_k32", 16384, 32),
    ]
    if args.profile:
        inps = make_sph_inputs(8192, 32, 42, dev)
        for _ in range(4): sph_fluid_wendland_c2(*inps)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, N, K) in enumerate(cases):
        inps = make_sph_inputs(N, K, 42 + idx, dev)
        rho_r, acc_r = ref_eager(*inps)
        rho_o, acc_o = sph_fluid_wendland_c2(*inps)
        torch.npu.synchronize()
        d_rho = (rho_o - rho_r).abs().max().item()
        d_acc = (acc_o - acc_r).abs().max().item()
        ok = torch.allclose(rho_o, rho_r, atol=1e-3, rtol=1e-4) and torch.allclose(acc_o, acc_r, atol=1e-3, rtol=1e-4)
        t_op = bench_us(lambda: sph_fluid_wendland_c2(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=10)
        roof = roofline_us(N, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} d_rho={d_rho:.2e} d_acc={d_acc:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
