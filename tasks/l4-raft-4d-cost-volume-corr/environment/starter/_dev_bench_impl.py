import argparse, math, time
import torch, torch_npu
from solution import raft_4d_cost_volume_corr

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_raft(B, H, W, C, r, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    f1 = torch.randn((B, H, W, C), generator=g, dtype=torch.float32) * 0.5
    f2_0 = torch.randn((B, H, W, C), generator=g, dtype=torch.float32) * 0.5
    f2_1 = torch.randn((B, H // 2, W // 2, C), generator=g, dtype=torch.float32) * 0.5
    f2_2 = torch.randn((B, H // 4, W // 4, C), generator=g, dtype=torch.float32) * 0.5
    f2_3 = torch.randn((B, H // 8, W // 8, C), generator=g, dtype=torch.float32) * 0.5
    ys = torch.arange(H, dtype=torch.float32).view(1, H, 1).expand(B, H, W)
    xs = torch.arange(W, dtype=torch.float32).view(1, 1, W).expand(B, H, W)
    flow = torch.randn((B, H, W, 2), generator=g, dtype=torch.float32) * 3.5
    coords = torch.stack([xs, ys], dim=-1) + flow
    return tuple(t.to(dev).contiguous() for t in (f1, f2_0, f2_1, f2_2, f2_3, coords))

def ref_eager(f1, f2_0, f2_1, f2_2, f2_3, coords, radius=4):
    B, H, W, C = f1.shape
    K = 2 * radius + 1
    P = K * K
    inv_sqrt_c = 1.0 / math.sqrt(C)
    pyrs = [f2_0, f2_1, f2_2, f2_3]
    offs = torch.arange(-radius, radius + 1, device=f1.device, dtype=torch.float32)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    dx_f = dx.reshape(1, 1, 1, P)
    dy_f = dy.reshape(1, 1, 1, P)
    b_idx = torch.arange(B, device=f1.device, dtype=torch.long).view(B, 1, 1, 1)
    outs = []
    for lvl, f2 in enumerate(pyrs):
        Hl, Wl = f2.shape[1], f2.shape[2]
        scale = 1.0 / (2 ** lvl)
        gx = coords[..., 0:1] * scale + dx_f
        gy = coords[..., 1:2] * scale + dy_f
        x0 = torch.floor(gx).long()
        y0 = torch.floor(gy).long()
        fx = gx - x0.float()
        fy = gy - y0.float()
        x1, y1 = x0 + 1, y0 + 1
        acc = torch.zeros((B, H, W, P), device=f1.device, dtype=torch.float32)
        for yi, xi, wi in [(y0, x0, (1-fy)*(1-fx)), (y0, x1, (1-fy)*fx), (y1, x0, fy*(1-fx)), (y1, x1, fy*fx)]:
            valid = (yi >= 0) & (yi < Hl) & (xi >= 0) & (xi < Wl)
            gathered = f2[b_idx, yi.clamp(0, Hl - 1), xi.clamp(0, Wl - 1)]
            dots = (gathered * f1.unsqueeze(3)).sum(dim=-1) * inv_sqrt_c
            acc = acc + wi * torch.where(valid, dots, torch.zeros_like(dots))
        outs.append(acc)
    return torch.cat(outs, dim=-1)

def roofline_us(B, H, W, C, r):
    npix = float(B * H * W)
    K = 2 * r + 1
    P = K * K
    bytes_rw = npix * ((1.0 + 1.328125) * C + 2.0 + 4.0 * P) * 4.0
    flops = npix * 4.0 * ((K + 1) * (K + 1) * 2.0 * C + P * 7.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=12):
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
        ("raft_sintel_b1_32x48_c128_r4", 1, 32, 48, 128, 4),
        ("raft_kitti_b1_48x64_c128_r4",  1, 48, 64, 128, 4),
        ("raft_hd_b2_48x64_c256_r4",     2, 48, 64, 256, 4),
    ]
    if args.profile:
        inp = make_raft(1, 48, 64, 128, 4, 42, dev)
        for _ in range(5): raft_4d_cost_volume_corr(*inp, 4)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for idx, (name, B, H, W, C, r) in enumerate(cases):
        inp = make_raft(B, H, W, C, r, 42 + idx, dev)
        ref = ref_eager(*inp, r)
        op = raft_4d_cost_volume_corr(*inp, r)
        torch.npu.synchronize()
        err = (op - ref).abs().max().item()
        ok = torch.allclose(op, ref, atol=2e-3, rtol=2e-3)
        t_op = bench_us(lambda: raft_4d_cost_volume_corr(*inp, r))
        t_eg = bench_us(lambda: ref_eager(*inp, r), warmup=2, iters=6)
        roof = roofline_us(B, H, W, C, r)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:30s} | ok={ok} err={err:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
