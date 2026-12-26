import argparse, math, time, torch, torch_npu
from solution import fused_add_rmsnorm_int8_quant

HBM_PEAK_BPS = 1.6e12

def ref_eager(x, residual, weight, eps=1e-6):
    x_res = (x.float() + residual.float()).to(torch.bfloat16)
    rms_inv = torch.rsqrt(x_res.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_res.float() * rms_inv * weight.float()
    scale = y.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    q = torch.round(y / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale, x_res

def roofline_us(M, H):
    bytes_rw = 7.0 * M * H + 2.0 * H + 4.0 * M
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
        ("decode_m16_h4096",     16, 4096),
        ("prefill_m512_h4096",  512, 4096),
        ("prefill_m2048_h4096", 2048, 4096),
    ]
    if args.profile:
        M, H = 2048, 4096
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        r = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        for _ in range(5): fused_add_rmsnorm_int8_quant(x, r, w)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, M, H in cases:
        torch.manual_seed(42)
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        r = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        q_ref, s_ref, xr_ref = ref_eager(x, r, w)
        q_op, s_op, xr_op = fused_add_rmsnorm_int8_quant(x, r, w)
        torch.npu.synchronize()

        dq = (q_op.int() - q_ref.int()).abs().max().item()
        ds = (s_op.float() - s_ref.float()).abs().max().item()
        dxr = (xr_op.float() - xr_ref.float()).abs().max().item()
        ok = (
            dq <= 1
            and torch.allclose(s_op.float(), s_ref.float(), atol=1e-4, rtol=1e-3)
            and torch.allclose(xr_op.float(), xr_ref.float(), atol=2e-2, rtol=2e-2)
        )
        t_op = bench_us(lambda: fused_add_rmsnorm_int8_quant(x, r, w), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(x, r, w), warmup=5, iters=15)
        roof = roofline_us(M, H)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} dq={dq} ds={ds:.2e} dxr={dxr:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
