import argparse, math, time, torch, torch_npu
from solution import batched_thomas_tridiag

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(dl, d, du, rhs):
    B, N = d.shape
    cp = torch.empty((B, N), dtype=torch.float32, device=d.device)
    dp = torch.empty((B, N), dtype=torch.float32, device=d.device)
    inv0 = 1.0 / d[:, 0]
    cp[:, 0] = (du[:, 0] * inv0) if N > 1 else 0.0
    dp[:, 0] = rhs[:, 0] * inv0
    for i in range(1, N):
        inv = 1.0 / (d[:, i] - dl[:, i] * cp[:, i - 1])
        cp[:, i] = (du[:, i] * inv) if i < N - 1 else 0.0
        dp[:, i] = (rhs[:, i] - dl[:, i] * dp[:, i - 1]) * inv
    x = torch.empty_like(dp)
    x[:, N - 1] = dp[:, N - 1]
    for i in range(N - 2, -1, -1):
        x[:, i] = dp[:, i] - cp[:, i] * x[:, i + 1]
    return x

def make_inputs(B, N, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    dl = (torch.rand((B, N), generator=g) - 0.5) * 1.2
    du = (torch.rand((B, N), generator=g) - 0.5) * 1.2
    dl[:, 0] = 0.0
    du[:, -1] = 0.0
    d = torch.abs(dl) + torch.abs(du) + 1.5 + torch.rand((B, N), generator=g)
    rhs = torch.randn((B, N), generator=g)
    return dl.to(dev).contiguous(), d.to(dev).contiguous(), du.to(dev).contiguous(), rhs.to(dev).contiguous()

def roofline_us(B, N):
    bytes_rw = 5.0 * B * N * 4.0
    flops = 8.0 * B * N
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=5, iters=15):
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
        ("thomas_b1024_n64",  1024,  64),
        ("thomas_b4096_n128", 4096, 128),
        ("thomas_b8192_n256", 8192, 256),
    ]
    if args.profile:
        dl, d, du, rhs = make_inputs(4096, 128, 42, dev)
        for _ in range(4): batched_thomas_tridiag(dl, d, du, rhs)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, N) in enumerate(cases):
        dl, d, du, rhs = make_inputs(B, N, 42 + idx, dev)
        x_ref = ref_eager(dl, d, du, rhs)
        x_op = batched_thomas_tridiag(dl, d, du, rhs)
        torch.npu.synchronize()
        diff = (x_op - x_ref).abs().max().item()
        ok = torch.allclose(x_op, x_ref, atol=1e-4, rtol=1e-4)
        t_op = bench_us(lambda: batched_thomas_tridiag(dl, d, du, rhs))
        t_eg = bench_us(lambda: ref_eager(dl, d, du, rhs), warmup=2, iters=5)
        roof = roofline_us(B, N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
