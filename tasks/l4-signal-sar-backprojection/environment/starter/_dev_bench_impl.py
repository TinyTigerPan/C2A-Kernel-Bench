import argparse, math, time, torch, torch_npu
from solution import sar_backprojection

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_sar_inputs(H, W, N_pulses, N_range, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    pulses_re = torch.randn((N_pulses, N_range), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(N_pulses))
    pulses_im = torch.randn((N_pulses, N_range), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(N_pulses))
    t = torch.linspace(-60.0, 60.0, N_pulses)
    plat_pos = torch.stack([
        t,
        torch.full_like(t, -120.0) + 2.0 * torch.sin(t * 0.05),
        torch.full_like(t, 80.0) + 1.0 * torch.cos(t * 0.05),
    ], dim=1)
    xs = torch.linspace(-30.0, 30.0, W)
    ys = torch.linspace(-30.0, 30.0, H)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    r0 = 100.0
    dr = 140.0 / float(N_range)
    k_phase = 2.0
    return (
        pulses_re.to(dev).contiguous(), pulses_im.to(dev).contiguous(),
        plat_pos.to(dev).contiguous(), xx.to(dev).contiguous(), yy.to(dev).contiguous(),
        r0, dr, k_phase,
    )

def ref_eager(pulses_re, pulses_im, plat_pos, img_x, img_y, r0, dr, k_phase):
    H, W = img_x.shape
    N_pulses, N_range = pulses_re.shape
    x = img_x.reshape(-1)
    y = img_y.reshape(-1)
    acc_re = torch.zeros_like(x)
    acc_im = torch.zeros_like(x)
    inv_dr = 1.0 / dr
    max_u = float(N_range - 1)
    chunk = 32
    for p0 in range(0, N_pulses, chunk):
        p1 = min(p0 + chunk, N_pulses)
        px = plat_pos[p0:p1, 0:1]; py = plat_pos[p0:p1, 1:2]; pz = plat_pos[p0:p1, 2:3]
        R = torch.sqrt((x.unsqueeze(0) - px) ** 2 + (y.unsqueeze(0) - py) ** 2 + pz ** 2)
        u = (R - r0) * inv_dr
        valid = (u >= 0.0) & (u < max_u)
        idx = torch.floor(u).to(torch.long).clamp(0, N_range - 2)
        frac = u - idx.to(torch.float32)
        pr = pulses_re[p0:p1]; pi = pulses_im[p0:p1]
        s_re = torch.gather(pr, 1, idx) * (1.0 - frac) + torch.gather(pr, 1, idx + 1) * frac
        s_im = torch.gather(pi, 1, idx) * (1.0 - frac) + torch.gather(pi, 1, idx + 1) * frac
        s_re = torch.where(valid, s_re, torch.zeros_like(s_re))
        s_im = torch.where(valid, s_im, torch.zeros_like(s_im))
        phi = k_phase * R
        c = torch.cos(phi); s = torch.sin(phi)
        acc_re = acc_re + (s_re * c - s_im * s).sum(dim=0)
        acc_im = acc_im + (s_re * s + s_im * c).sum(dim=0)
    return acc_re.view(H, W), acc_im.view(H, W)

def roofline_us(H, W, N_pulses, N_range):
    bytes_rw = (2 * N_pulses * N_range + 3 * N_pulses + 4 * H * W) * 4.0
    flops = H * W * N_pulses * 45.0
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
        ("sar_64x64_p128_r512",    64,  64, 128,  512),
        ("sar_128x128_p256_r512", 128, 128, 256,  512),
        ("sar_128x128_p512_r1024",128, 128, 512, 1024),
    ]
    if args.profile:
        inp = make_sar_inputs(128, 128, 512, 1024, 42, dev)
        for _ in range(4): sar_backprojection(*inp)
        torch.npu.synchronize()
        return
    for idx, (name, H, W, Np, Nr) in enumerate(cases):
        inp = make_sar_inputs(H, W, Np, Nr, 5056 + idx, dev)
        rr, ri = ref_eager(*inp)
        orr, ori = sar_backprojection(*inp)
        torch.npu.synchronize()
        err = max((orr - rr).abs().max().item(), (ori - ri).abs().max().item())
        t_op = bench_us(lambda: sar_backprojection(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(H, W, Np, Nr)
        print(f"{name:24s} err={err:.2e} op={t_op:8.2f}us eager={t_eg:8.2f}us sp={t_eg/t_op:6.2f}x HAP={min(100.0, roof/t_op*100):5.2f}%")

if __name__ == "__main__":
    main()
