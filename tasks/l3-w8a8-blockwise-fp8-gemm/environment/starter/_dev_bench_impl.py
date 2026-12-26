import math, time
import torch, torch_npu
from solution import w8a8_blockwise_fp8_gemm

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313e12

def build_fp8_e4m3fn_lut(device):
    vals = []
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0:
            vals.append(s * (m * (2.0 ** -9)))
        elif e == 15 and m == 7:
            vals.append(0.0)
        else:
            vals.append(s * (1.0 + m * 0.125) * (2.0 ** (e - 7)))
    return torch.tensor(vals, dtype=torch.float32, device=device)

def sample_finite_fp8_u8(shape, device):
    # Exclude 0x7F and 0xFF (NaN in E4M3FN) and extreme large exps so outputs stay O(1)
    # Sample biased exp in 0..10 (values up to 15.0) with random sign & mantissa
    sign = torch.randint(0, 2, shape, dtype=torch.uint8, device=device) << 7
    exp = torch.randint(0, 11, shape, dtype=torch.uint8, device=device) << 3
    man = torch.randint(0, 8, shape, dtype=torch.uint8, device=device)
    return sign | exp | man

def ref_eager(a_q, b_q, a_scale, b_scale, lut):
    M, K = a_q.shape
    N = b_q.shape[0]
    if M == 0:
        return torch.empty(0, N, dtype=torch.bfloat16, device=a_q.device)
    a_f = lut[a_q.long()].view(M, K // 128, 128) * a_scale.unsqueeze(-1)
    b_f = lut[b_q.long()].view(N // 128, 128, K // 128, 128) * b_scale.unsqueeze(1).unsqueeze(-1)
    return torch.matmul(a_f.view(M, K).to(torch.bfloat16), b_f.view(N, K).to(torch.bfloat16).t())


def roofline_us(M, N, K):
    total_bytes = M * K * 1.0 + N * K * 1.0 + M * (K / 128.0) * 4.0 + (N / 128.0) * (K / 128.0) * 4.0 + M * N * 2.0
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
    lut = build_fp8_e4m3fn_lut(dev)
    cases = [
        ("decode_m16_n4096_k4096",    16, 4096, 4096),
        ("prefill_m256_n4096_k4096", 256, 4096, 4096),
        ("prefill_m1024_n4096_k4096", 1024, 4096, 4096),
    ]
    sps, haps = [], []
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(500 + idx)
        a_q = sample_finite_fp8_u8((M, K), dev)
        b_q = sample_finite_fp8_u8((N, K), dev)
        a_sc = torch.rand(M, K // 128, dtype=torch.float32, device=dev) * 0.05 + 0.01
        b_sc = torch.rand(N // 128, K // 128, dtype=torch.float32, device=dev) * 0.05 + 0.01
        y_ref = ref_eager(a_q, b_q, a_sc, b_sc, lut)
        y_op = w8a8_blockwise_fp8_gemm(a_q, b_q, a_sc, b_sc)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=4e-2, rtol=4e-2)
        t_op = bench_us(lambda: w8a8_blockwise_fp8_gemm(a_q, b_q, a_sc, b_sc))
        t_eg = bench_us(lambda: ref_eager(a_q, b_q, a_sc, b_sc, lut), warmup=5, iters=15)
        roof = roofline_us(M, N, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} diff={diff:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    gm = lambda xs: math.exp(sum(math.log(max(v, 1e-9)) for v in xs) / len(xs))
    print(f"[DEV] Geomean speedup={gm(sps):.3f}x | Geomean HAP={gm(haps):.1f}%")

if __name__ == "__main__":
    main()
