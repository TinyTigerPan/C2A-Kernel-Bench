import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import qwen4_hc_down_silu

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313e12

def ref_eager(xn, w_down, R):
    acc = F.linear(xn.float(), w_down[:R + 4].float())
    lr = F.silu(acc[:, :R] * 0.25).to(torch.bfloat16)
    inj = acc[:, R:R + 4].to(torch.bfloat16)
    return lr, inj

def roofline_us(M, HD, R):
    DN = R + 4
    bytes_rw = (M * HD + DN * HD + M * DN) * 2.0
    flops = 2.0 * M * HD * DN
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=6, iters=20):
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
        ("decode_64_HD10240_R320",    64,   10240, 320),
        ("prefill_512_HD10240_R320",  512,  10240, 320),
        ("prefill_2048_HD10240_R320", 2048, 10240, 320),
    ]
    if args.profile:
        M, HD, R = 512, 10240, 320
        xn = torch.randn(M, HD, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(R + 4, HD, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(HD))
        lr = torch.empty(M, R, dtype=torch.bfloat16, device=dev)
        inj = torch.empty(M, 4, dtype=torch.bfloat16, device=dev)
        for _ in range(3):
            qwen4_hc_down_silu(lr, inj, xn, w)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, M, HD, R in cases:
        torch.manual_seed(42)
        xn = torch.randn(M, HD, dtype=torch.bfloat16, device=dev) * 0.1
        w = torch.randn(R + 4, HD, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(HD))
        lr = torch.empty(M, R, dtype=torch.bfloat16, device=dev)
        inj = torch.empty(M, 4, dtype=torch.bfloat16, device=dev)
        qwen4_hc_down_silu(lr, inj, xn, w)
        torch.npu.synchronize()
        lr_ref, inj_ref = ref_eager(xn, w, R)
        dlr = (lr.float() - lr_ref.float()).abs().max().item()
        dinj = (inj.float() - inj_ref.float()).abs().max().item()
        ok = torch.allclose(lr.float(), lr_ref.float(), atol=3.5e-2, rtol=3.5e-2) and torch.allclose(inj.float(), inj_ref.float(), atol=3.5e-2, rtol=3.5e-2)
        t_op = bench_us(lambda: qwen4_hc_down_silu(lr, inj, xn, w))
        t_eg = bench_us(lambda: ref_eager(xn, w, R))
        roof = roofline_us(M, HD, R)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} lr={dlr:.2e} inj={dinj:.2e} | op={t_op:9.2f}us eager={t_eg:8.2f}us | {sp:6.3f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
