import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import triangle_mul_outgoing

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(a_proj, a_gate, b_proj, b_gate, out_gate, ln_w, ln_b, eps=1e-5):
    a = a_proj.float() * torch.sigmoid(a_gate.float())
    b = b_proj.float() * torch.sigmoid(b_gate.float())
    t = torch.einsum("bikc,bjkc->bijc", a, b)
    t_norm = F.layer_norm(t, (t.size(-1),), ln_w.float(), ln_b.float(), eps)
    out = t_norm * torch.sigmoid(out_gate.float())
    return out.to(torch.bfloat16)

def roofline_us(B, N, C):
    bytes_rw = 6 * B * N * N * C * 2.0 + 2 * C * 4.0
    flops = 2.0 * B * N * N * N * C
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        ("tri_mul_b1_n128_c64",  1, 128,  64),
        ("tri_mul_b2_n128_c128", 2, 128, 128),
        ("tri_mul_b1_n256_c128", 1, 256, 128),
    ]
    if args.profile:
        B, N, C = 1, 128, 128
        a_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        a_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        b_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        b_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        o_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        lw = torch.ones(C, dtype=torch.float32, device=dev)
        lb = torch.zeros(C, dtype=torch.float32, device=dev)
        for _ in range(4):
            triangle_mul_outgoing(a_p, a_g, b_p, b_g, o_g, lw, lb)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, N, C) in enumerate(cases):
        torch.manual_seed(42 + idx)
        a_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        a_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        b_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        b_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        o_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        lw = torch.randn(C, dtype=torch.float32, device=dev) * 0.5 + 1.0
        lb = torch.randn(C, dtype=torch.float32, device=dev) * 0.1
        y_ref = ref_eager(a_p, a_g, b_p, b_g, o_g, lw, lb)
        y_op = triangle_mul_outgoing(a_p, a_g, b_p, b_g, o_g, lw, lb)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=3.5e-2, rtol=3.5e-2)
        t_op = bench_us(lambda: triangle_mul_outgoing(a_p, a_g, b_p, b_g, o_g, lw, lb))
        t_eg = bench_us(lambda: ref_eager(a_p, a_g, b_p, b_g, o_g, lw, lb), warmup=3, iters=8)
        roof = roofline_us(B, N, C)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
