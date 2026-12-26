import argparse, math, time, torch, torch_npu
from solution import complex_matched_filter_power

HBM_PEAK_BPS = 1.6e12

def ref_eager(x_re, x_im, h_re, h_im, window):
    z_re = (x_re * h_re + x_im * h_im) * window
    z_im = (x_im * h_re - x_re * h_im) * window
    power = z_re * z_re + z_im * z_im
    return z_re, z_im, power

def roofline_us(B, N):
    bytes_rw = (5 * B * N + 3 * N) * 4.0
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
        ("radar_b256_n4096",  256,  4096),
        ("sar_b512_n16384",   512, 16384),
        ("radio_b256_n65536", 256, 65536),
    ]
    if args.profile:
        B, N = 512, 16384
        x_re = torch.randn((B, N), dtype=torch.float32, device=dev)
        x_im = torch.randn((B, N), dtype=torch.float32, device=dev)
        h_re = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        h_im = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        window = torch.hann_window(N, dtype=torch.float32, device=dev)
        for _ in range(5): complex_matched_filter_power(x_re, x_im, h_re, h_im, window)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, N in cases:
        torch.manual_seed(42)
        x_re = torch.randn((B, N), dtype=torch.float32, device=dev)
        x_im = torch.randn((B, N), dtype=torch.float32, device=dev)
        h_re = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        h_im = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        window = torch.hann_window(N, dtype=torch.float32, device=dev)

        r_zr, r_zi, r_pw = ref_eager(x_re, x_im, h_re, h_im, window)
        o_zr, o_zi, o_pw = complex_matched_filter_power(x_re, x_im, h_re, h_im, window)
        torch.npu.synchronize()

        diff = max((o_zr - r_zr).abs().max().item(), (o_zi - r_zi).abs().max().item(), (o_pw - r_pw).abs().max().item())
        ok = (
            torch.allclose(o_zr, r_zr, atol=1e-4, rtol=1e-4)
            and torch.allclose(o_zi, r_zi, atol=1e-4, rtol=1e-4)
            and torch.allclose(o_pw, r_pw, atol=1e-4, rtol=1e-4)
        )

        t_op = bench_us(lambda: complex_matched_filter_power(x_re, x_im, h_re, h_im, window), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(x_re, x_im, h_re, h_im, window), warmup=5, iters=15)
        roof = roofline_us(B, N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:20s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
