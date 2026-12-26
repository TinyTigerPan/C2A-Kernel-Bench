import argparse, math, time, torch, torch_npu
from solution import nv12_to_rgb_norm

HBM_PEAK_BPS = 1.6e12

def ref_eager(y_plane, uv_plane, mean, inv_std):
    B, H, W = y_plane.shape
    y = y_plane.float() / 255.0
    uv = uv_plane.view(B, H // 2, W // 2, 2).float() / 255.0 - 0.5
    uv = uv.unsqueeze(2).unsqueeze(4).expand(B, H // 2, 2, W // 2, 2, 2).reshape(B, H, W, 2)
    u = uv[..., 0]
    v = uv[..., 1]
    r = (y + 1.5748 * v).clamp(0.0, 1.0)
    g = (y - 0.1873 * u - 0.4681 * v).clamp(0.0, 1.0)
    b = (y + 1.8556 * u).clamp(0.0, 1.0)
    rgb = torch.stack([r, g, b], dim=1)
    out = (rgb - mean.view(1, 3, 1, 1)) * inv_std.view(1, 3, 1, 1)
    return out.to(torch.float16)

def roofline_us(B, H, W):
    bytes_rw = 7.5 * B * H * W + 24.0
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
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
        ("hd720_b1",   1,  720, 1280),
        ("fhd1080_b1", 1, 1080, 1920),
        ("fhd1080_b4", 4, 1080, 1920),
    ]
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=dev)
    inv_std = torch.tensor([1.0/0.229, 1.0/0.224, 1.0/0.225], dtype=torch.float32, device=dev)
    if args.profile:
        B, H, W = 1, 1080, 1920
        y = torch.randint(0, 256, (B, H, W), dtype=torch.uint8, device=dev)
        uv = torch.randint(0, 256, (B, H // 2, W), dtype=torch.uint8, device=dev)
        for _ in range(5): nv12_to_rgb_norm(y, uv, mean, inv_std)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, H, W in cases:
        torch.manual_seed(42)
        y = torch.randint(0, 256, (B, H, W), dtype=torch.uint8, device=dev)
        uv = torch.randint(0, 256, (B, H // 2, W), dtype=torch.uint8, device=dev)
        ref = ref_eager(y, uv, mean, inv_std)
        op = nv12_to_rgb_norm(y, uv, mean, inv_std)
        torch.npu.synchronize()

        diff = (op.float() - ref.float()).abs().max().item()
        ok = op.dtype == torch.float16 and tuple(op.shape) == (B, 3, H, W) and torch.allclose(op.float(), ref.float(), atol=1e-2, rtol=1e-2)

        t_op = bench_us(lambda: nv12_to_rgb_norm(y, uv, mean, inv_std), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(y, uv, mean, inv_std), warmup=5, iters=15)
        roof = roofline_us(B, H, W)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:16s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
