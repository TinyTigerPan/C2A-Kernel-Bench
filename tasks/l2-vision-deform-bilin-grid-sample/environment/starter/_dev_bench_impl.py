import argparse
import math
import time
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from solution import deform_bilinear_grid_sample

HBM_PEAK_BPS = 1.6e12


def ref_eager(feat, grid, attn_weights):
    feat_nchw = feat.permute(0, 3, 1, 2).contiguous().float()
    sampled = F.grid_sample(feat_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    out = (sampled * attn_weights.unsqueeze(1)).sum(dim=-1).permute(0, 2, 1).contiguous().to(torch.bfloat16)
    return out


def roofline_us(B, H, W, C, N, P):
    # Effective gather traffic: min(feat_size, B*N*P*4*C*2) + grid + attn + out
    feat_bytes = float(B) * H * W * C * 2.0
    gather_bytes = min(feat_bytes, float(B) * N * P * 4.0 * C * 2.0)
    ctrl_bytes = float(B) * N * P * 3.0 * 4.0
    out_bytes = float(B) * N * C * 2.0
    return ((gather_bytes + ctrl_bytes + out_bytes) / HBM_PEAK_BPS) * 1e6


def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args()
    dev = torch.device("npu:0")

    if args.profile:
        B, H, W, C, N, P = 4, 64, 64, 256, 2048, 4
        feat = (torch.randn((B, H, W, C), device=dev) * 0.5).to(torch.bfloat16)
        grid = torch.empty((B, N, P, 2), device=dev).uniform_(-1.1, 1.1)
        attn = torch.softmax(torch.randn((B, N, P), device=dev), dim=-1)
        for _ in range(5):
            deform_bilinear_grid_sample(feat, grid, attn)
        torch.npu.synchronize()
        return

    cases = [
        ("bev_b1_64x64_c256_n1k_p4",   1,  64,  64, 256, 1024, 4),
        ("detr_b2_128x128_c128_n4k_p8",2, 128, 128, 128, 4096, 8),
        ("bev_b2_128x128_c256_n8k_p4", 2, 128, 128, 256, 8192, 4),
    ]
    sps, haps = [], []
    all_ok = True
    for idx, (name, B, H, W, C, N, P) in enumerate(cases):
        torch.manual_seed(200 + idx)
        feat = (torch.randn((B, H, W, C), device=dev) * 0.5).to(torch.bfloat16)
        grid = torch.empty((B, N, P, 2), device=dev).uniform_(-1.1, 1.1)
        attn = torch.softmax(torch.randn((B, N, P), device=dev), dim=-1)
        ro = ref_eager(feat, grid, attn)
        oo = deform_bilinear_grid_sample(feat, grid, attn)
        torch.npu.synchronize()
        diff = (oo.float() - ro.float()).abs().max().item()
        ok = torch.allclose(oo.float(), ro.float(), atol=2e-2, rtol=2e-2)
        all_ok = all_ok and ok
        t_op = bench_us(lambda: deform_bilinear_grid_sample(feat, grid, attn), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(feat, grid, attn), warmup=5, iters=15)
        roof = roofline_us(B, H, W, C, N, P)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp)
        haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    gm_sp = math.exp(sum(math.log(x) for x in sps) / len(sps))
    gm_hap = math.exp(sum(math.log(max(x, 1e-6)) for x in haps) / len(haps))
    print(f"[DEV] Geomean speedup={gm_sp:.3f}x | Geomean HAP={gm_hap:.1f}%")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
