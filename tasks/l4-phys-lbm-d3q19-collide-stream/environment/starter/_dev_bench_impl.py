import argparse, math, time, torch, torch_npu
from solution import lbm_d3q19_collide_stream

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

CX  = [0, 1,-1, 0, 0, 0, 0, 1,-1, 1,-1, 1,-1, 1,-1, 0, 0, 0, 0]
CY  = [0, 0, 0, 1,-1, 0, 0, 1,-1,-1, 1, 0, 0, 0, 0, 1,-1, 1,-1]
CZ  = [0, 0, 0, 0, 0, 1,-1, 0, 0, 0, 0, 1,-1,-1, 1, 1,-1,-1, 1]
OPP = [0, 2, 1, 4, 3, 6, 5, 8, 7,10, 9,12,11,14,13,16,15,18,17]
WQ  = [1.0/3.0] + [1.0/18.0]*6 + [1.0/36.0]*12

def ref_eager(f_in, solid, omega=1.25):
    dev = f_in.device
    solid_b = solid != 0
    f_loc = torch.empty_like(f_in)
    for q in range(19):
        # Pull from (z - CZ[q], y - CY[q], x - CX[q]) == roll by (+CZ[q], +CY[q], +CX[q])
        shifts = (CZ[q], CY[q], CX[q])
        pulled = torch.roll(f_in[..., q], shifts=shifts, dims=(0, 1, 2))
        nbr_solid = torch.roll(solid_b, shifts=shifts, dims=(0, 1, 2))
        f_loc[..., q] = torch.where(nbr_solid, f_in[..., OPP[q]], pulled)

    rho = f_loc.sum(dim=-1)
    cx_t = torch.tensor(CX, dtype=torch.float32, device=dev)
    cy_t = torch.tensor(CY, dtype=torch.float32, device=dev)
    cz_t = torch.tensor(CZ, dtype=torch.float32, device=dev)
    wq_t = torch.tensor(WQ, dtype=torch.float32, device=dev)

    rho_safe = torch.where(solid_b, torch.ones_like(rho), rho)
    ux = (f_loc * cx_t).sum(dim=-1) / rho_safe
    uy = (f_loc * cy_t).sum(dim=-1) / rho_safe
    uz = (f_loc * cz_t).sum(dim=-1) / rho_safe
    u2 = ux*ux + uy*uy + uz*uz

    eu = ux.unsqueeze(-1)*cx_t + uy.unsqueeze(-1)*cy_t + uz.unsqueeze(-1)*cz_t
    feq = wq_t * rho_safe.unsqueeze(-1) * (1.0 + 3.0*eu + 4.5*eu*eu - 1.5*u2.unsqueeze(-1))
    f_out = (1.0 - omega) * f_loc + omega * feq
    f_out = torch.where(solid_b.unsqueeze(-1), f_in, f_out)
    rho_out = torch.where(solid_b, torch.zeros_like(rho), rho)
    vel_out = torch.stack([ux, uy, uz], dim=-1)
    vel_out = torch.where(solid_b.unsqueeze(-1), torch.zeros_like(vel_out), vel_out)
    return f_out, rho_out, vel_out

def make_lbm_state(NZ, NY, NX, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Physical initial equilibrium around rho~1.0, small Mach u~0.05 + central solid sphere obstacle
    rho0 = 1.0 + (torch.rand((NZ, NY, NX), generator=g) - 0.5) * 0.08
    u0 = (torch.rand((NZ, NY, NX, 3), generator=g) - 0.5) * 0.1
    cx_t = torch.tensor(CX, dtype=torch.float32)
    cy_t = torch.tensor(CY, dtype=torch.float32)
    cz_t = torch.tensor(CZ, dtype=torch.float32)
    wq_t = torch.tensor(WQ, dtype=torch.float32)
    u2 = (u0 * u0).sum(dim=-1, keepdim=True)
    eu = u0[..., 0:1]*cx_t + u0[..., 1:2]*cy_t + u0[..., 2:3]*cz_t
    f_in = wq_t * rho0.unsqueeze(-1) * (1.0 + 3.0*eu + 4.5*eu*eu - 1.5*u2)
    f_in = (f_in + (torch.rand_like(f_in) - 0.5) * 1e-3).clamp(min=1e-4)

    zz, yy, xx = torch.meshgrid(torch.arange(NZ), torch.arange(NY), torch.arange(NX), indexing="ij")
    r_sph = min(NZ, NY, NX) * 0.22
    solid = (((zz - NZ/2.0)**2 + (yy - NY/2.0)**2 + (xx - NX/2.0)**2) <= r_sph**2).to(torch.uint8)
    return f_in.to(dev).contiguous(), solid.to(dev).contiguous()

def roofline_us(NZ, NY, NX):
    cells = NZ * NY * NX
    bytes_rw = cells * (19 * 4 + 1 + 19 * 4 + 4 * 4)
    flops = cells * 210.0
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
        ("lbm_32x32x32", 32, 32, 32, 1.25),
        ("lbm_48x48x48", 48, 48, 48, 1.40),
        ("lbm_64x64x64", 64, 64, 64, 1.50),
    ]
    if args.profile:
        f_in, solid = make_lbm_state(48, 48, 48, 42, dev)
        for _ in range(4): lbm_d3q19_collide_stream(f_in, solid, 1.4)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, NZ, NY, NX, om) in enumerate(cases):
        f_in, solid = make_lbm_state(NZ, NY, NX, 42 + idx, dev)
        fr, rr, vr = ref_eager(f_in, solid, om)
        fo, ro, vo = lbm_d3q19_collide_stream(f_in, solid, om)
        torch.npu.synchronize()
        df = (fo - fr).abs().max().item()
        dr = (ro - rr).abs().max().item()
        dv = (vo - vr).abs().max().item()
        ok = (torch.allclose(fo, fr, atol=1e-4, rtol=1e-4)
              and torch.allclose(ro, rr, atol=1e-4, rtol=1e-4)
              and torch.allclose(vo, vr, atol=1e-4, rtol=1e-4))
        t_op = bench_us(lambda: lbm_d3q19_collide_stream(f_in, solid, om))
        t_eg = bench_us(lambda: ref_eager(f_in, solid, om), warmup=3, iters=10)
        roof = roofline_us(NZ, NY, NX)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:16s} | ok={ok} df={df:.2e} dr={dr:.2e} dv={dv:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
