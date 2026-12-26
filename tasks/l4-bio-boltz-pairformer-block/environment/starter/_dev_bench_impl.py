import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import boltz_pairformer_block

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(z, out_ap, out_ag, out_bp, out_bg, out_g,
              in_ap, in_ag, in_bp, in_bg, in_g,
              ln_out_w, ln_out_b, ln_in_w, ln_in_b, ln_tr_w, ln_tr_b,
              w_gate, w_up, w_down, eps=1e-5):
    ao = out_ap.float() * torch.sigmoid(out_ag.float())
    bo = out_bp.float() * torch.sigmoid(out_bg.float())
    to = torch.einsum("bikc,bjkc->bijc", ao, bo)
    tri_out = F.layer_norm(to, (to.size(-1),), ln_out_w.float(), ln_out_b.float(), eps) * torch.sigmoid(out_g.float())

    ai = in_ap.float() * torch.sigmoid(in_ag.float())
    bi = in_bp.float() * torch.sigmoid(in_bg.float())
    ti = torch.einsum("bkic,bkjc->bijc", ai, bi)
    tri_in = F.layer_norm(ti, (ti.size(-1),), ln_in_w.float(), ln_in_b.float(), eps) * torch.sigmoid(in_g.float())

    z_mid = z.float() + tri_out + tri_in
    h = F.layer_norm(z_mid, (z_mid.size(-1),), ln_tr_w.float(), ln_tr_b.float(), eps)
    g = torch.matmul(h, w_gate.float())
    u = torch.matmul(h, w_up.float())
    act = F.silu(g) * u
    out = z_mid + torch.matmul(act, w_down.float())
    return out.to(torch.bfloat16)

def make_inputs(B, N, C, H, seed, dev):
    torch.manual_seed(seed)
    mk = lambda s: (torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * s).contiguous()
    z = mk(0.25)
    out_ap, out_ag, out_bp, out_bg, out_g = mk(0.2), mk(1.0), mk(0.2), mk(1.0), mk(1.0)
    in_ap,  in_ag,  in_bp,  in_bg,  in_g  = mk(0.2), mk(1.0), mk(0.2), mk(1.0), mk(1.0)
    ln_out_w = torch.randn(C, device=dev) * 0.3 + 1.0
    ln_out_b = torch.randn(C, device=dev) * 0.05
    ln_in_w  = torch.randn(C, device=dev) * 0.3 + 1.0
    ln_in_b  = torch.randn(C, device=dev) * 0.05
    ln_tr_w  = torch.randn(C, device=dev) * 0.3 + 1.0
    ln_tr_b  = torch.randn(C, device=dev) * 0.05
    w_gate = (torch.randn(C, H, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(C))).contiguous()
    w_up   = (torch.randn(C, H, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(C))).contiguous()
    w_down = (torch.randn(H, C, dtype=torch.bfloat16, device=dev) * (1.0 / math.sqrt(H))).contiguous()
    return (z, out_ap, out_ag, out_bp, out_bg, out_g,
            in_ap, in_ag, in_bp, in_bg, in_g,
            ln_out_w, ln_out_b, ln_in_w, ln_in_b, ln_tr_w, ln_tr_b,
            w_gate, w_up, w_down)

def roofline_us(B, N, C, H):
    bytes_rw = (12.0 * B * N * N * C + 3.0 * C * H) * 2.0 + 6.0 * C * 4.0
    flops = 4.0 * B * N * N * N * C + 6.0 * B * N * N * C * H
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=8):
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
        ("pairformer_b1_n64_c64",   1,  64,  64, 128),
        ("pairformer_b1_n128_c64",  1, 128,  64, 128),
        ("pairformer_b1_n128_c128", 1, 128, 128, 256),
    ]
    if args.profile:
        inp = make_inputs(1, 64, 64, 128, 42, dev)
        for _ in range(3): boltz_pairformer_block(*inp)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, N, C, H) in enumerate(cases):
        inp = make_inputs(B, N, C, H, 5026 + idx, dev)
        y_ref = ref_eager(*inp)
        y_op = boltz_pairformer_block(*inp)
        torch.npu.synchronize()
        diff = (y_op.float() - y_ref.float()).abs().max().item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=5e-2, rtol=5e-2)
        t_op = bench_us(lambda: boltz_pairformer_block(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=2, iters=6)
        roof = roofline_us(B, N, C, H)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:24s} | ok={ok} diff={diff:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
