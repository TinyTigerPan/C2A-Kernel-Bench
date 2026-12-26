import argparse, math, time
import torch, torch_npu
import torch.nn.functional as F
from solution import hdrnet_bilateral_grid_slice

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_hdrnet_inputs(B, H, W, D_g, H_g, W_g, seed, dev):
    torch.manual_seed(seed)
    grid = (torch.randn((B, 12, D_g, H_g, W_g), dtype=torch.float32, device=dev) * 0.5).contiguous()
    guide = torch.rand((B, H, W), dtype=torch.float32, device=dev).contiguous()
    img = torch.rand((B, 3, H, W), dtype=torch.float32, device=dev).contiguous()
    return grid, guide, img

def ref_hdrnet(grid, guide, img):
    B, _, H, W = img.shape
    dev = img.device
    ux = (2.0 * (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / W - 1.0).view(1, 1, 1, W).expand(B, 1, H, W)
    uy = (2.0 * (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H - 1.0).view(1, 1, H, 1).expand(B, 1, H, W)
    uz = (2.0 * guide.clamp(0.0, 1.0) - 1.0).unsqueeze(1)
    coords = torch.stack([ux, uy, uz], dim=-1)
    sliced = F.grid_sample(grid, coords, mode="bilinear", padding_mode="border", align_corners=False).squeeze(2)
    A = sliced.view(B, 3, 4, H, W)
    return (A[:, :, :3] * img.unsqueeze(1)).sum(dim=2) + A[:, :, 3]

def roofline_us(B, H, W, D_g, H_g, W_g):
    bytes_rw = (B * 12 * D_g * H_g * W_g + B * H * W * (1 + 3 + 3)) * 4
    flops = B * H * W * (12 * 15 + 18)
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
        ("hdr_b1_512x512_g8x16x16",    1, 512,  512,  8,  16, 16),
        ("hdr_b2_720x1280_g8x16x16",   2, 720,  1280, 8,  16, 16),
        ("hdr_b1_1080x1920_g16x16x16", 1, 1080, 1920, 16, 16, 16),
    ]
    if args.profile:
        inp = make_hdrnet_inputs(2, 720, 1280, 8, 16, 16, 1028, dev)
        for _ in range(3):
            hdrnet_bilateral_grid_slice(*inp)
        torch.npu.synchronize()
        return
    sps, haps = [], []
    for name, B, H, W, Dg, Hg, Wg in cases:
        inp = make_hdrnet_inputs(B, H, W, Dg, Hg, Wg, 300 + H + Dg, dev)
        ref = ref_hdrnet(*inp)
        got = hdrnet_bilateral_grid_slice(*inp)
        torch.npu.synchronize()
        max_err = (got - ref).abs().max().item()
        ok = max_err < 1e-3
        t_op = bench_us(lambda: hdrnet_bilateral_grid_slice(*inp), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_hdrnet(*inp), warmup=2, iters=8)
        roof = roofline_us(B, H, W, Dg, Hg, Wg)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} (err={max_err:.2e}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
