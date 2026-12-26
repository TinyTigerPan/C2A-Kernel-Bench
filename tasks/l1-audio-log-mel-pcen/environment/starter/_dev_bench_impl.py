import argparse, math, time, torch, torch_npu
from solution import audio_log_mel_pcen

HBM_PEAK_BPS = 1.6e12

def ref_eager(energy, smooth_m, alpha, delta, root_r, eps=1e-6):
    a = alpha.view(1, 1, -1)
    d = delta.view(1, 1, -1)
    r = root_r.view(1, 1, -1)
    gain = torch.exp(-a * torch.log(eps + smooth_m))
    base = energy * gain + d
    return torch.exp(r * torch.log(base)) - torch.exp(r * torch.log(d))

def roofline_us(B, T, F):
    bytes_rw = (3 * B * T * F + 3 * F) * 4.0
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
        ("asr_b16_t512_f80",   16,  512,  80),
        ("asr_b32_t1024_f128", 32, 1024, 128),
        ("asr_b16_t2048_f128", 16, 2048, 128),
    ]
    if args.profile:
        B, T, F = 32, 1024, 128
        energy = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        smooth_m = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        alpha = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.5, 0.98)
        delta = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(1.0, 3.0)
        root_r = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.25, 0.75)
        for _ in range(5): audio_log_mel_pcen(energy, smooth_m, alpha, delta, root_r, 1e-6)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, T, F in cases:
        torch.manual_seed(42)
        energy = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        smooth_m = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        alpha = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.5, 0.98)
        delta = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(1.0, 3.0)
        root_r = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.25, 0.75)

        ref = ref_eager(energy, smooth_m, alpha, delta, root_r, 1e-6)
        op = audio_log_mel_pcen(energy, smooth_m, alpha, delta, root_r, 1e-6)
        torch.npu.synchronize()

        diff = (op - ref).abs().max().item()
        ok = op.dtype == torch.float32 and tuple(op.shape) == (B, T, F) and torch.allclose(op, ref, atol=5e-4, rtol=5e-4)

        t_op = bench_us(lambda: audio_log_mel_pcen(energy, smooth_m, alpha, delta, root_r, 1e-6), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(energy, smooth_m, alpha, delta, root_r, 1e-6), warmup=5, iters=15)
        roof = roofline_us(B, T, F)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:20s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
