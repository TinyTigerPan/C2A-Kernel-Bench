import argparse, math, time, torch, torch_npu
from solution import forward

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(x, y, gamma=1.0):
    B, N, D = x.shape
    M = y.shape[1]
    dmat = (x.unsqueeze(2) - y.unsqueeze(1)).pow(2).sum(dim=-1)
    inf = float("inf")
    R = torch.full((B, N + 1, M + 1), inf, dtype=torch.float32, device=x.device)
    R[:, 0, 0] = 0.0
    for p in range(2, N + M + 1):
        i_min = max(1, p - M)
        i_max = min(N, p - 1)
        ii = torch.arange(i_min, i_max + 1, device=x.device)
        jj = p - ii
        r0 = R[:, ii - 1, jj - 1]
        r1 = R[:, ii - 1, jj]
        r2 = R[:, ii, jj - 1]
        vals = torch.stack([r0, r1, r2], dim=-1)
        m = vals.min(dim=-1).values
        s = m - gamma * torch.log(torch.exp((m.unsqueeze(-1) - vals) / gamma).sum(dim=-1))
        R[:, ii, jj] = dmat[:, ii - 1, jj - 1] + s
    return R[:, N, M].contiguous()

def roofline_us(B, N, M, D):
    bytes_rw = B * (N * D + M * D + 1) * 4.0
    flops = B * N * M * (3.0 * D + 16.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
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
        ("sdtw_ts_b32_n64_m64_d16",      32,  64,  64, 16, 1.0),
        ("sdtw_audio_b40_n128_m128_d32", 40, 128, 128, 32, 1.0),
        ("sdtw_speech_b40_n256_m256_d32",40, 256, 256, 32, 0.5),
    ]
    if args.profile:
        torch.manual_seed(4101)
        x = (torch.randn(40, 128, 32, device=dev) * 0.5).contiguous()
        y = (torch.randn(40, 128, 32, device=dev) * 0.5).contiguous()
        for _ in range(3): forward(x, y, 1.0)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, N, M, D, gamma) in enumerate(cases):
        torch.manual_seed(4100 + idx)
        x = (torch.randn(B, N, D, device=dev) * 0.5).contiguous()
        y = (torch.randn(B, M, D, device=dev) * 0.5).contiguous()
        y_ref = ref_eager(x, y, gamma)
        y_op = forward(x, y, gamma)
        torch.npu.synchronize()
        diff = (y_op - y_ref).abs().max().item()
        rel_l2 = ((y_op - y_ref).norm() / y_ref.norm().clamp_min(1e-8)).item()
        ok = torch.allclose(y_op, y_ref, atol=1e-3, rtol=1e-3) and (rel_l2 <= 5e-4)
        t_op = bench_us(lambda: forward(x, y, gamma), warmup=2, iters=8)
        t_eg = bench_us(lambda: ref_eager(x, y, gamma), warmup=1, iters=2)
        roof = roofline_us(B, N, M, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:30s} | ok={ok} max={diff:.2e} relL2={rel_l2:.2e} | op={t_op:8.1f}us eager={t_eg:10.1f}us | {sp:6.1f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
