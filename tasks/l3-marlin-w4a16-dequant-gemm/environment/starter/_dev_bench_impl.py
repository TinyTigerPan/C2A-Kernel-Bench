import math, sys, time
import torch, torch_npu
from solution import marlin_w4a16_dequant_gemm

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313e12

def ref_eager(x, w_q4, scales):
    M, K = x.shape
    N = w_q4.shape[0]
    if M == 0:
        return torch.empty(0, N, dtype=torch.bfloat16, device=x.device)
    lo = (w_q4 & 0xF).to(torch.float32) - 8.0
    hi = ((w_q4 >> 4) & 0xF).to(torch.float32) - 8.0
    w_int = torch.stack([lo, hi], dim=-1).view(N, K // 128, 128)
    w_deq = (w_int * scales.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)
    return torch.matmul(x, w_deq.t())

def roofline_us(M, N, K):
    total_bytes = M * K * 2.0 + N * (K / 2.0) + N * (K / 128.0) * 2.0 + M * N * 2.0
    flops = 2.0 * M * N * K
    return max(total_bytes / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        ("decode_m16_n4096_k4096",   16, 4096, 4096),
        ("decode_m64_n4096_k4096",   64, 4096, 4096),
        ("prefill_m512_n4096_k4096", 512, 4096, 4096),
    ]
    sps, haps, all_ok = [], [], True
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(400 + idx)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
        w_q4 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
        scales = (torch.rand(N, K // 128, dtype=torch.bfloat16, device=dev) * 0.02 + 0.005)
        y_ref = ref_eager(x, w_q4, scales)
        y_op = marlin_w4a16_dequant_gemm(x, w_q4, scales)
        torch.npu.synchronize()
        valid_meta = (isinstance(y_op, torch.Tensor) and y_op.shape == (M, N)
                      and y_op.dtype == torch.bfloat16 and y_op.device == dev
                      and torch.isfinite(y_op).all().item())
        diff = (y_op.float() - y_ref.float()).abs().max().item() if valid_meta else float("inf")
        ok = valid_meta and torch.allclose(y_op.float(), y_ref.float(), atol=4e-2, rtol=4e-2)
        all_ok = all_ok and ok
        t_op = bench_us(lambda: marlin_w4a16_dequant_gemm(x, w_q4, scales))
        t_eg = bench_us(lambda: ref_eager(x, w_q4, scales), warmup=5, iters=15)
        roof = roofline_us(M, N, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    gm = lambda xs: math.exp(sum(math.log(max(v, 1e-9)) for v in xs) / len(xs))
    print(f"[DEV] Geomean speedup={gm(sps):.3f}x | Geomean HAP={gm(haps):.1f}%")
    if not all_ok:
        sys.exit(1)

if __name__ == "__main__":
    main()
