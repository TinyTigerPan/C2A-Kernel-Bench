import math, time
import torch, torch_npu
from solution import fast_walsh_hadamard_transform

HBM_PEAK_BPS = 1.6e12

def ref_eager(x, scale=None):
    M, N = x.shape
    if scale is None:
        scale = 1.0 / math.sqrt(N)
    if M == 0:
        return torch.empty_like(x)
    y = x.float()
    h = 1
    while h < N:
        y = y.view(M, N // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(M, N)
        h *= 2
    return (y * scale).to(torch.bfloat16)

def roofline_us(M, N):
    return (2.0 * M * N * 2.0 / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("decode_m64_n1024",    64,   1024),
        ("prefill_m1024_n2048", 1024, 2048),
        ("prefill_m4096_n4096", 4096, 4096),
    ]
    sps, haps = [], []
    for idx, (name, M, N) in enumerate(cases):
        torch.manual_seed(100 + idx)
        x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        y_ref = ref_eager(x)
        y_op = fast_walsh_hadamard_transform(x)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=3e-2, rtol=3e-2)
        t_op = bench_us(lambda: fast_walsh_hadamard_transform(x))
        t_eg = bench_us(lambda: ref_eager(x), warmup=5, iters=15)
        roof = roofline_us(M, N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    gm = lambda xs: math.exp(sum(math.log(max(v, 1e-9)) for v in xs) / len(xs))
    print(f"[DEV] Geomean speedup={gm(sps):.3f}x | Geomean HAP={gm(haps):.1f}%")

if __name__ == "__main__":
    main()
