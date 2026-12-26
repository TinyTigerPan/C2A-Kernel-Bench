import argparse, math, time, torch, torch_npu
from solution import heston_mc_antithetic

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_heston_inputs(B, P_paths, N_steps, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    spot    = 80.0 + 40.0 * torch.rand((B,), generator=g)
    strike  = spot * (0.85 + 0.30 * torch.rand((B,), generator=g))
    barrier = spot * (1.25 + 0.55 * torch.rand((B,), generator=g))
    v0      = 0.02 + 0.06 * torch.rand((B,), generator=g)
    kappa   = 1.0 + 3.0 * torch.rand((B,), generator=g)
    theta   = 0.02 + 0.06 * torch.rand((B,), generator=g)
    xi      = 0.2 + 0.5 * torch.rand((B,), generator=g)
    rho     = -0.85 + 0.65 * torch.rand((B,), generator=g)
    r       = 0.01 + 0.05 * torch.rand((B,), generator=g)
    T       = 0.5 + 1.5 * torch.rand((B,), generator=g)
    z1 = torch.randn((P_paths, N_steps), generator=g, dtype=torch.float32)
    z2 = torch.randn((P_paths, N_steps), generator=g, dtype=torch.float32)
    return tuple(t.to(dev).contiguous() for t in (spot, strike, barrier, v0, kappa, theta, xi, rho, r, T, z1, z2))

def ref_eager(spot, strike, barrier, v0, kappa, theta, xi, rho, r, T, z1, z2):
    B = spot.shape[0]
    P_paths, N_steps = z1.shape
    dt = (T / float(N_steps)).unsqueeze(1)
    sqrt_dt = torch.sqrt(dt)
    s1r = torch.sqrt((1.0 - rho * rho).clamp(min=0.0)).unsqueeze(1)
    logS0 = torch.log(spot).unsqueeze(1)
    logB = torch.log(barrier).unsqueeze(1)
    disc = torch.exp(-r * T)
    kap = kappa.unsqueeze(1); th = theta.unsqueeze(1); xi_u = xi.unsqueeze(1)
    rho_u = rho.unsqueeze(1); r_u = r.unsqueeze(1); K_u = strike.unsqueeze(1)

    logS_p = logS0.expand(B, P_paths).clone()
    v_p = v0.unsqueeze(1).expand(B, P_paths).clone()
    maxS_p = logS_p.clone()
    logS_n = logS_p.clone(); v_n = v_p.clone(); maxS_n = logS_p.clone()

    for t in range(N_steps):
        g1 = z1[:, t].unsqueeze(0); g2 = z2[:, t].unsqueeze(0)
        dW1 = sqrt_dt * g1
        dW2 = sqrt_dt * (rho_u * g1 + s1r * g2)
        vp = v_p.clamp(min=0.0); svp = torch.sqrt(vp)
        v_p = v_p + kap * (th - vp) * dt + xi_u * svp * dW2
        logS_p = logS_p + (r_u - 0.5 * vp) * dt + svp * dW1
        maxS_p = torch.maximum(maxS_p, logS_p)
        vn = v_n.clamp(min=0.0); svn = torch.sqrt(vn)
        v_n = v_n + kap * (th - vn) * dt - xi_u * svn * dW2
        logS_n = logS_n + (r_u - 0.5 * vn) * dt - svn * dW1
        maxS_n = torch.maximum(maxS_n, logS_n)

    pay_p = torch.where(maxS_p < logB, (torch.exp(logS_p) - K_u).clamp(min=0.0), torch.zeros_like(logS_p))
    pay_n = torch.where(maxS_n < logB, (torch.exp(logS_n) - K_u).clamp(min=0.0), torch.zeros_like(logS_n))
    return disc * (pay_p + pay_n).sum(dim=1) / float(2 * P_paths)

def roofline_us(B, P_paths, N_steps):
    bytes_rw = (11 * B + 2 * P_paths * N_steps) * 4.0
    flops = B * P_paths * 2.0 * N_steps * 22.0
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
        ("heston_b64_p512_s64",    64,  512,  64),
        ("heston_b128_p1024_s64", 128, 1024,  64),
        ("heston_b256_p1024_s128",256, 1024, 128),
    ]
    if args.profile:
        inp = make_heston_inputs(256, 1024, 128, 42, dev)
        for _ in range(4): heston_mc_antithetic(*inp)
        torch.npu.synchronize()
        return
    for idx, (name, B, Pp, Ns) in enumerate(cases):
        inp = make_heston_inputs(B, Pp, Ns, 6066 + idx, dev)
        ref = ref_eager(*inp)
        out = heston_mc_antithetic(*inp)
        torch.npu.synchronize()
        err = (out - ref).abs().max().item()
        t_op = bench_us(lambda: heston_mc_antithetic(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=2, iters=6)
        roof = roofline_us(B, Pp, Ns)
        print(f"{name:24s} err={err:.2e} op={t_op:8.2f}us eager={t_eg:9.2f}us sp={t_eg/t_op:6.2f}x HAP={min(100.0, roof/t_op*100):5.2f}%")

if __name__ == "__main__":
    main()
