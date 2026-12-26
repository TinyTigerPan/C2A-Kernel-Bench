import argparse, math, time, torch, torch_npu
from solution import natten_3d_spatiotemporal_attn

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(q, k, v, rpb, kt, kh, kw, sm_scale=None):
    B, T, H, W, Heads, D = q.shape
    if sm_scale is None: sm_scale = D ** -0.5
    nt, nh, nw = kt // 2, kh // 2, kw // 2
    ti = torch.arange(T, device=q.device)
    yi = torch.arange(H, device=q.device)
    xi = torch.arange(W, device=q.device)
    t0 = (ti - nt).clamp(min=0, max=T - kt)
    h0 = (yi - nh).clamp(min=0, max=H - kh)
    w0 = (xi - nw).clamp(min=0, max=W - kw)
    kt_i = t0[:, None] + torch.arange(kt, device=q.device)[None, :]
    kh_i = h0[:, None] + torch.arange(kh, device=q.device)[None, :]
    kw_i = w0[:, None] + torch.arange(kw, device=q.device)[None, :]
    rt = kt_i - ti[:, None] + (kt - 1)
    rh = kh_i - yi[:, None] + (kh - 1)
    rw = kw_i - xi[:, None] + (kw - 1)
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = []
    for dt in range(kt):
        tt, r_t = kt_i[:, dt], rt[:, dt]
        kf_t = kf[:, tt]
        for dh in range(kh):
            yy, r_h = kh_i[:, dh], rh[:, dh]
            kf_th = kf_t[:, :, yy]
            for dw in range(kw):
                xx, r_w = kw_i[:, dw], rw[:, dw]
                k_sel = kf_th[:, :, :, xx]
                dot = (qf * k_sel).sum(dim=-1) * sm_scale
                bias = rpb[:, r_t[:, None, None], r_h[None, :, None], r_w[None, None, :]].permute(1, 2, 3, 0).unsqueeze(0)
                scores.append(dot + bias)
    attn = torch.softmax(torch.stack(scores, dim=-1), dim=-1)
    out = torch.zeros_like(qf)
    idx = 0
    for dt in range(kt):
        vf_t = vf[:, kt_i[:, dt]]
        for dh in range(kh):
            vf_th = vf_t[:, :, kh_i[:, dh]]
            for dw in range(kw):
                out = out + attn[..., idx:idx+1] * vf_th[:, :, :, kw_i[:, dw]]
                idx += 1
    return out.to(torch.bfloat16)

def roofline_us(B, T, H, W, Heads, D, kt, kh, kw):
    bytes_rw = 4.0 * B * T * H * W * Heads * D * 2.0 + Heads * (2*kt-1) * (2*kh-1) * (2*kw-1) * 4.0
    flops = 4.0 * B * T * H * W * Heads * (kt * kh * kw) * D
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
        ("vid_t4_12x12_h4_k333_d64", 1, 4, 12, 12, 4, 64, 3, 3, 3),
        ("vid_t6_16x16_h4_k333_d64", 1, 6, 16, 16, 4, 64, 3, 3, 3),
        ("vid_t4_12x12_h8_k355_d32", 1, 4, 12, 12, 8, 32, 3, 5, 5),
    ]
    if args.profile:
        B, T, H, W, Heads, D, kt, kh, kw = 1, 6, 16, 16, 4, 64, 3, 3, 3
        q = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*kt-1, 2*kh-1, 2*kw-1, dtype=torch.float32, device=dev) * 0.1
        for _ in range(5): natten_3d_spatiotemporal_attn(q, k, v, rpb, kt, kh, kw)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, T, H, W, Heads, D, kt, kh, kw in cases:
        torch.manual_seed(42)
        q = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, T, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*kt-1, 2*kh-1, 2*kw-1, dtype=torch.float32, device=dev) * 0.1
        ref = ref_eager(q, k, v, rpb, kt, kh, kw)
        got = natten_3d_spatiotemporal_attn(q, k, v, rpb, kt, kh, kw)
        torch.npu.synchronize()
        diff = (got.float() - ref.float()).abs().max().item()
        ok = torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2)
        t_op = bench_us(lambda: natten_3d_spatiotemporal_attn(q, k, v, rpb, kt, kh, kw), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(q, k, v, rpb, kt, kh, kw), warmup=2, iters=5)
        roof = roofline_us(B, T, H, W, Heads, D, kt, kh, kw)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} max={diff:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
