import math, time, sys
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import cufinufft_es_spread_3d

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_nufft(x, y, z, c_re, c_im, N, beta, w):
    dev = x.device
    inv_2pi = 1.0 / (2.0 * math.pi)
    gx = x * (N * inv_2pi)
    gy = y * (N * inv_2pi)
    gz = z * (N * inv_2pi)
    half = w // 2
    inv_half = 2.0 / float(w)
    i0x = torch.floor(gx).to(torch.int64) - (half - 1)
    i0y = torch.floor(gy).to(torch.int64) - (half - 1)
    i0z = torch.floor(gz).to(torch.int64) - (half - 1)
    ks = torch.arange(w, device=dev, dtype=torch.int64)
    def phi_1d(i0, g):
        idx = i0.unsqueeze(1) + ks.unsqueeze(0)
        s = idx.float() - g.unsqueeze(1)
        arg = (1.0 - (s * inv_half) ** 2).clamp(min=0.0)
        return torch.exp(beta * (torch.sqrt(arg) - 1.0)), torch.remainder(idx, N)
    px, ix = phi_1d(i0x, gx)
    py, iy = phi_1d(i0y, gy)
    pz, iz = phi_1d(i0z, gz)
    grid_re = torch.zeros(N * N * N, dtype=torch.float32, device=dev)
    grid_im = torch.zeros(N * N * N, dtype=torch.float32, device=dev)
    M = x.shape[0]
    chunk = 16384
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        w3 = (pz[s:e, :, None, None] * py[s:e, None, :, None] * px[s:e, None, None, :]).reshape(-1)
        idx3 = (iz[s:e, :, None, None] * (N * N) + iy[s:e, None, :, None] * N + ix[s:e, None, None, :]).reshape(-1)
        cre = c_re[s:e].repeat_interleave(w * w * w)
        cim = c_im[s:e].repeat_interleave(w * w * w)
        grid_re.scatter_add_(0, idx3, cre * w3)
        grid_im.scatter_add_(0, idx3, cim * w3)
    return grid_re.view(N, N, N), grid_im.view(N, N, N)

def roofline_us(M, N, w):
    bytes_rw = (M * 5 + N * N * N * 2) * 4
    flops = M * (3.0 * w * 10.0 + 4.0 * w * w * w)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("nufft_m16384_n32_w6",  16384, 32, 13.8, 6),
        ("nufft_m65536_n32_w6",  65536, 32, 13.8, 6),
        ("nufft_m65536_n64_w6",  65536, 64, 13.8, 6),
    ]
    sps, haps = [], []
    for i, (name, M, N, beta, w_val) in enumerate(cases):
        torch.manual_seed(4500 + i)
        x = torch.rand(M, dtype=torch.float32, device=dev) * (2.0 * math.pi)
        y = torch.rand(M, dtype=torch.float32, device=dev) * (2.0 * math.pi)
        z = torch.rand(M, dtype=torch.float32, device=dev) * (2.0 * math.pi)
        c_re = torch.randn(M, dtype=torch.float32, device=dev)
        c_im = torch.randn(M, dtype=torch.float32, device=dev)
        r_re, r_im = ref_nufft(x, y, z, c_re, c_im, N, beta, w_val)
        g_re, g_im = cufinufft_es_spread_3d(x, y, z, c_re, c_im, N, beta, w_val)
        torch.npu.synchronize()
        err = max((g_re - r_re).abs().max().item(), (g_im - r_im).abs().max().item())
        ok = err < 1e-3
        t_op = bench_us(lambda: cufinufft_es_spread_3d(x, y, z, c_re, c_im, N, beta, w_val), 3, 10)
        t_eg = bench_us(lambda: ref_nufft(x, y, z, c_re, c_im, N, beta, w_val), 2, 5)
        roof = roofline_us(M, N, w_val)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} (err={err:.2e}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
