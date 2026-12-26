import math, time, torch, torch_npu
import torch.nn.functional as F
from solution import video_causal_conv3d_cached

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12
VEC_PEAK_FLOPS = 19.6e12

def make_inputs(B, Ci, Co, T, H, W, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(B, Ci, T, H, W, generator=g) * 0.25).to(dev, torch.bfloat16).contiguous()
    tc = (torch.randn(B, Ci, 2, H, W, generator=g) * 0.25).to(dev, torch.bfloat16).contiguous()
    w = (torch.randn(Co, Ci, 3, 3, 3, generator=g) * (1.0 / math.sqrt(Ci * 27))).to(dev, torch.bfloat16).contiguous()
    b = (torch.randn(Co, generator=g) * 0.05).to(dev, torch.bfloat16).contiguous()
    gw = (torch.randn(Co, generator=g) * 0.1 + 1.0).to(dev, torch.bfloat16).contiguous()
    gb = (torch.randn(Co, generator=g) * 0.05).to(dev, torch.bfloat16).contiguous()
    return x, tc, w, b, gw, gb

def ref_eager(x, tc, w, b, gw, gb, G, eps=1e-6):
    x_cat = torch.cat([tc, x], dim=2)
    y = F.conv3d(x_cat.float(), w.float(), b.float(), stride=1, padding=(0, 1, 1))
    y_gn = F.group_norm(y, G, gw.float(), gb.float(), eps)
    return F.silu(y_gn).to(torch.bfloat16)

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

if __name__ == "__main__":
    dev = torch.device("npu:0")
    cases = [
        ("wan_vae_b1_c64_t4_16x16",   1,  64,  64, 4, 16, 16,  8),
        ("wan_vae_b1_c128_t4_16x16",  1, 128, 128, 4, 16, 16, 16),
        ("wan_vae_b1_c64_t8_32x32",   1,  64,  64, 8, 32, 32,  8),
    ]
    for name, B, Ci, Co, T, H, W, G in cases:
        inp = make_inputs(B, Ci, Co, T, H, W, dev)
        ref = ref_eager(*inp, G, 1e-6)
        out = video_causal_conv3d_cached(*inp, G, 1e-6)
        torch.npu.synchronize()
        diff = (out.float() - ref.float()).abs()
        t_op = bench_us(lambda: video_causal_conv3d_cached(*inp, G, 1e-6))
        t_eg = bench_us(lambda: ref_eager(*inp, G, 1e-6))
        print(f"{name:28s} max={diff.max().item():.5f} mean={diff.mean().item():.6f} op={t_op:.1f}us eager={t_eg:.1f}us sp={t_eg/t_op:.2f}x")
