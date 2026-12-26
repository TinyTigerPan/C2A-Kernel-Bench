import argparse, math, time
import torch, torch_npu
from solution import video_softmax_splat_warp

HBM_PEAK_BPS = 1.6e12

def make_softsplat_inputs(B, C, H, W, seed, dev):
    torch.manual_seed(seed)
    img = torch.rand((B, C, H, W), dtype=torch.float32, device=dev)
    yy = torch.linspace(-1.0, 1.0, H, device=dev).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=dev).view(1, 1, 1, W)
    dx = 8.0 * torch.sin(3.14 * yy) + 4.0 * torch.cos(2.5 * xx) + 1.5 * torch.randn((B, 1, H, W), device=dev)
    dy = 6.0 * torch.cos(2.8 * xx) - 4.0 * torch.sin(2.2 * yy) + 1.5 * torch.randn((B, 1, H, W), device=dev)
    flow = torch.cat([dx, dy], dim=1).contiguous()
    metric = (torch.randn((B, 1, H, W), dtype=torch.float32, device=dev) * 4.0).contiguous()
    return img, flow, metric

def ref_softsplat(img, flow, metric):
    B, C, H, W = img.shape
    dev = img.device
    HW = H * W
    ez = torch.exp(metric.clamp(-20.0, 20.0))
    gy = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H, 1)
    gx = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, 1, W)
    fx = gx + flow[:, 0:1]
    fy = gy + flow[:, 1:2]
    x0 = fx.floor().to(torch.int64)
    y0 = fy.floor().to(torch.int64)
    wx1 = fx - x0.float()
    wx0 = 1.0 - wx1
    wy1 = fy - y0.float()
    wy0 = 1.0 - wy1

    num = torch.zeros((B, C, HW), dtype=torch.float32, device=dev)
    den = torch.zeros((B, 1, HW), dtype=torch.float32, device=dev)
    img_flat = img.reshape(B, C, HW)
    ez_flat = ez.reshape(B, 1, HW)

    for ox, wx in ((0, wx0), (1, wx1)):
        for oy, wy in ((0, wy0), (1, wy1)):
            tx = x0 + ox
            ty = y0 + oy
            valid = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
            w = (wx * wy * valid.float()).reshape(B, 1, HW) * ez_flat
            idx = (ty.clamp(0, H - 1) * W + tx.clamp(0, W - 1)).reshape(B, 1, HW)
            den.scatter_add_(2, idx, w)
            num.scatter_add_(2, idx.expand(B, C, HW), img_flat * w)

    den = den.reshape(B, 1, H, W)
    num = num.reshape(B, C, H, W)
    return torch.where(den == 0.0, torch.zeros_like(num), num / (den + 1e-7))

def roofline_us(B, C, H, W):
    bytes_rw = B * H * W * (2 * C + 3) * 4
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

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
        ("vid_b1_c3_256x256",  1, 3,  256, 256),
        ("vid_b2_c3_512x512",  2, 3,  512, 512),
        ("vid_b1_c16_256x512", 1, 16, 256, 512),
    ]
    if args.profile:
        inp = make_softsplat_inputs(2, 3, 512, 512, 715, dev)
        for _ in range(3):
            video_softmax_splat_warp(*inp)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for name, B, C, H, W in cases:
        inp = make_softsplat_inputs(B, C, H, W, 200 + C + H, dev)
        ref = ref_softsplat(*inp)
        got = video_softmax_splat_warp(*inp)
        torch.npu.synchronize()
        max_err = (got - ref).abs().max().item()
        ok = max_err < 1e-3
        t_op = bench_us(lambda: video_softmax_splat_warp(*inp), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_softsplat(*inp), warmup=2, iters=8)
        roof = roofline_us(B, C, H, W)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} (err={max_err:.2e}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
