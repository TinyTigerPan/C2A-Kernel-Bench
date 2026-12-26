import argparse, math, time, torch, torch_npu
from solution import forward

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(x, w_packed, w_scale):
    N, K5 = w_packed.shape
    w = w_packed.to(torch.int32)
    t0 = (w % 3) - 1; w = w // 3
    t1 = (w % 3) - 1; w = w // 3
    t2 = (w % 3) - 1; w = w // 3
    t3 = (w % 3) - 1; w = w // 3
    t4 = (w % 3) - 1
    wt = torch.stack([t0, t1, t2, t3, t4], dim=-1).reshape(N, K5 * 5).to(torch.float32)
    y = (x.float() @ wt.t()) * w_scale[None, :]
    return y.to(torch.bfloat16).contiguous()

def roofline_us(M, N, K):
    bytes_rw = M * K * 2.0 + N * (K // 5) * 1.0 + N * 4.0 + M * N * 2.0
    flops = 2.0 * M * N * K
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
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
        ("bitnet_decode_m1_n2560_k2560", 1, 2560, 2560),
        ("bitnet_decode_m1_n6912_k2560", 1, 6912, 2560),
        ("bitnet_batch_m8_n2560_k6880",  8, 2560, 6880),
    ]
    if args.profile:
        torch.manual_seed(3801)
        x = (torch.randn(1, 2560, device=dev) * 0.25).to(torch.bfloat16).contiguous()
        wp = torch.randint(0, 243, (6912, 512), dtype=torch.uint8, device=dev).contiguous()
        ws = (torch.rand(6912, device=dev) * 0.1 + 0.02).to(torch.float32).contiguous()
        for _ in range(5): forward(x, wp, ws)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(3800 + idx)
        x = (torch.randn(M, K, device=dev) * 0.25).to(torch.bfloat16).contiguous()
        wp = torch.randint(0, 243, (N, K // 5), dtype=torch.uint8, device=dev).contiguous()
        ws = (torch.rand(N, device=dev) * 0.1 + 0.02).to(torch.float32).contiguous()
        y_ref = ref_eager(x, wp, ws)
        y_op = forward(x, wp, ws)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        rel_l2 = ((y_op.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-8)).item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=0.05, rtol=0.015) and (rel_l2 <= 0.005)
        t_op = bench_us(lambda: forward(x, wp, ws))
        t_eg = bench_us(lambda: ref_eager(x, wp, ws), warmup=2, iters=6)
        roof = roofline_us(M, N, K)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:30s} | ok={ok} max={diff:.2e} relL2={rel_l2:.2e} | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
