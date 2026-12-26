import argparse, math, time, torch, torch_npu
from solution import csr_spmm_balanced

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def make_powerlaw_csr(M, K, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    u = torch.rand(M, generator=g)
    deg = torch.zeros(M, dtype=torch.int32)
    low = u < 0.90
    med = (u >= 0.90) & (u < 0.98)
    hub = u >= 0.98
    deg[low] = torch.randint(0, 17, (int(low.sum()),), generator=g, dtype=torch.int32)
    deg[med] = torch.randint(16, min(97, K + 1), (int(med.sum()),), generator=g, dtype=torch.int32)
    hi_hub = min(1024, K)
    lo_hub = min(256, hi_hub)
    deg[hub] = torch.randint(lo_hub, hi_hub + 1, (int(hub.sum()),), generator=g, dtype=torch.int32)
    row_ptr = torch.zeros(M + 1, dtype=torch.int32)
    row_ptr[1:] = torch.cumsum(deg, dim=0)
    nnz = int(row_ptr[-1].item())
    col_idx = torch.randint(0, K, (nnz,), generator=g, dtype=torch.int32)
    values = (torch.rand(nnz, generator=g, dtype=torch.float32) - 0.5) * 0.4
    return row_ptr.to(dev).contiguous(), col_idx.to(dev).contiguous(), values.to(dev).contiguous()

def ref_eager(row_ptr, col_idx, values, B_mat):
    M = row_ptr.size(0) - 1
    N = B_mat.size(1)
    counts = (row_ptr[1:] - row_ptr[:-1]).long()
    row_ids = torch.repeat_interleave(torch.arange(M, device=B_mat.device), counts)
    gathered = B_mat.index_select(0, col_idx.long()) * values.unsqueeze(1)
    C = torch.zeros((M, N), dtype=torch.float32, device=B_mat.device)
    C.index_add_(0, row_ids, gathered)
    return C

def roofline_us(M, K, N, NNZ):
    bytes_rw = (M + 1) * 4.0 + NNZ * 8.0 + (K + M) * N * 4.0
    flops = 2.0 * NNZ * N
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=12):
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
        ("spmm_m4096_n64_skew",   4096,  4096,  64),
        ("spmm_m8192_n128_skew",  8192,  8192, 128),
        ("spmm_m16384_n64_skew",  16384, 16384, 64),
    ]
    if args.profile:
        rp, ci, va = make_powerlaw_csr(4096, 4096, 42, dev)
        B_mat = torch.randn(4096, 64, device=dev) * 0.5
        for _ in range(4): csr_spmm_balanced(rp, ci, va, B_mat)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, M, K, N) in enumerate(cases):
        rp, ci, va = make_powerlaw_csr(M, K, 2026 + idx, dev)
        torch.manual_seed(3026 + idx)
        B_mat = torch.randn(K, N, dtype=torch.float32, device=dev) * 0.5
        c_ref = ref_eager(rp, ci, va, B_mat)
        c_op = csr_spmm_balanced(rp, ci, va, B_mat)
        torch.npu.synchronize()
        diff = (c_op - c_ref).abs().max().item()
        ok = torch.allclose(c_op, c_ref, atol=1e-3, rtol=1e-3)
        t_op = bench_us(lambda: csr_spmm_balanced(rp, ci, va, B_mat))
        t_eg = bench_us(lambda: ref_eager(rp, ci, va, B_mat), warmup=2, iters=6)
        roof = roofline_us(M, K, N, int(va.numel()))
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
