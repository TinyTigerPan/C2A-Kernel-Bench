import argparse, math, time, torch, torch_npu
from solution import hy_v4_ihc_superfused

HBM_PEAK_BPS = 1.6e12

def ref_eager(residual_in, x, post_in, weight, hc_scale, hc_base, norm_w,
              magnitude=2.0, hc_eps=0.0, rms_eps=1e-6, var_eps=1e-6):
    M, S, H = residual_in.shape
    if M == 0:
        return (torch.empty(0, H, dtype=torch.bfloat16, device=residual_in.device),
                torch.empty(0, 4, dtype=torch.float32, device=residual_in.device),
                residual_in)
    if x is not None:
        res_out = (post_in.unsqueeze(-1) * x.float().unsqueeze(1) + residual_in.float()).to(torch.bfloat16)
    else:
        res_out = residual_in
    R = res_out.float()
    R_flat = R.reshape(M, 4 * H)
    mixes = torch.matmul(R_flat, weight.t())
    rstd = torch.rsqrt(R_flat.pow(2).mean(dim=-1, keepdim=True) + rms_eps)
    pre = torch.sigmoid(mixes[:, :4] * rstd * hc_scale[0] + hc_base[:4]) + hc_eps
    post_out = magnitude * torch.sigmoid(mixes[:, 4:] * rstd * hc_scale[1] + hc_base[4:]) + hc_eps
    y = (pre.unsqueeze(-1) * R).sum(dim=1)
    rnorm = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + var_eps)
    hidden = (y * rnorm * norm_w.float()).to(torch.bfloat16)
    return hidden, post_out, res_out

def roofline_us(M, H, has_post):
    # Read: residual_in (M*4*H*2) + weight (8*4*H*4) + norm_w (H*2) + opt x (M*H*2) + opt post_in (M*4*4)
    # Write: hidden_out (M*H*2) + post_out (M*4*4) + opt residual_out (M*4*H*2)
    b = (M * 4 * H + M * H + H) * 2.0 + 8 * 4 * H * 4.0 + M * 4 * 4.0
    if has_post:
        b += (M * H + M * 4 * H) * 2.0 + M * 4 * 4.0
    return (b / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=8, iters=25):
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
        ("decode_m32_h4096_post",   32,  4096, True),
        ("prefill_m256_h4096_post", 256, 4096, True),
        ("prefill_m512_h6144_post", 512, 6144, True),
    ]
    if args.profile:
        M, H = 256, 4096
        r_in = torch.randn(M, 4, H, dtype=torch.bfloat16, device=dev) * 0.5
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        p_in = torch.rand(M, 4, dtype=torch.float32, device=dev) * 0.5
        W = torch.randn(8, 4 * H, dtype=torch.float32, device=dev) * 0.02
        sc = torch.tensor([0.1, 0.1], dtype=torch.float32, device=dev)
        bs = torch.zeros(8, dtype=torch.float32, device=dev)
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            hy_v4_ihc_superfused(r_in, x, p_in, W, sc, bs, nw)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for i, (name, M, H, has_post) in enumerate(cases):
        torch.manual_seed(3000 + i)
        r_in = torch.randn(M, 4, H, dtype=torch.bfloat16, device=dev) * 0.5
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5 if has_post else None
        p_in = torch.rand(M, 4, dtype=torch.float32, device=dev) * 0.5 if has_post else None
        W = torch.randn(8, 4 * H, dtype=torch.float32, device=dev) * 0.02
        sc = torch.tensor([0.1, 0.1], dtype=torch.float32, device=dev)
        bs = torch.zeros(8, dtype=torch.float32, device=dev)
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)

        rh, rp, rr = ref_eager(r_in, x, p_in, W, sc, bs, nw)
        oh, op, or_ = hy_v4_ihc_superfused(r_in, x, p_in, W, sc, bs, nw)
        torch.npu.synchronize()
        dh = (oh.float() - rh.float()).abs().max().item()
        dp = (op - rp).abs().max().item()
        dr = (or_.float() - rr.float()).abs().max().item()
        ok = (torch.allclose(oh.float(), rh.float(), atol=3.5e-2, rtol=3.5e-2)
              and torch.allclose(op, rp, atol=2e-3, rtol=2e-3)
              and torch.allclose(or_.float(), rr.float(), atol=2e-2, rtol=2e-2))

        t_op = bench_us(lambda: hy_v4_ihc_superfused(r_in, x, p_in, W, sc, bs, nw))
        t_eg = bench_us(lambda: ref_eager(r_in, x, p_in, W, sc, bs, nw), warmup=5, iters=15)
        roof = roofline_us(M, H, has_post)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} h={dh:.2e} p={dp:.2e} r={dr:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
