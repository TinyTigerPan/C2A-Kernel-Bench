import argparse, math, time, torch, torch_npu
from solution import natten_2d_neighborhood_attn

HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

def ref_eager(q, k, v, rpb, KS, scale=None):
    B, H, W, Heads, D = q.shape
    if scale is None: scale = D ** -0.5
    nh = KS // 2
    yi = torch.arange(H, device=q.device)
    xi = torch.arange(W, device=q.device)
    ni_start = (yi - nh).clamp(min=0, max=H - KS)
    nj_start = (xi - nh).clamp(min=0, max=W - KS)
    offs = torch.arange(KS, device=q.device)
    ky = ni_start[:, None] + offs[None, :]
    kx = nj_start[:, None] + offs[None, :]
    rpb_y = ky - yi[:, None] + (KS - 1)
    rpb_x = kx - xi[:, None] + (KS - 1)
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = []
    for ki in range(KS):
        ky_i, rpb_yi = ky[:, ki], rpb_y[:, ki]
        for kj in range(KS):
            kx_j, rpb_xj = kx[:, kj], rpb_x[:, kj]
            k_sel = kf[:, ky_i][:, :, kx_j]
            dot = (qf * k_sel).sum(dim=-1) * scale
            bias = rpb[:, rpb_yi[:, None], rpb_xj[None, :]].permute(1, 2, 0).unsqueeze(0)
            scores.append(dot + bias)
    attn = torch.softmax(torch.stack(scores, dim=-1), dim=-1)
    out = torch.zeros_like(qf)
    idx = 0
    for ki in range(KS):
        ky_i = ky[:, ki]
        for kj in range(KS):
            kx_j = kx[:, kj]
            out = out + attn[..., idx:idx+1] * vf[:, ky_i][:, :, kx_j]
            idx += 1
    return out.to(torch.bfloat16)

def roofline_us(B, H, W, Heads, D, KS):
    bytes_rw = 4.0 * B * H * W * Heads * D * 2.0 + Heads * (2 * KS - 1) * (2 * KS - 1) * 4.0
    flops = 4.0 * B * H * W * Heads * KS * KS * D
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
        ("nat_56x56_h4_k7",  1, 56, 56,  4, 64, 7),
        ("nat_28x28_h8_k7",  2, 28, 28,  8, 64, 7),
        ("dit_64x64_h12_k5", 1, 64, 64, 12, 64, 5),
    ]
    if args.profile:
        B, H, W, Heads, D, KS = 1, 56, 56, 4, 64, 7
        q = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*KS-1, 2*KS-1, dtype=torch.float32, device=dev) * 0.1
        for _ in range(5): natten_2d_neighborhood_attn(q, k, v, rpb, KS)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, H, W, Heads, D, KS in cases:
        torch.manual_seed(42)
        q = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        k = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        v = torch.randn(B, H, W, Heads, D, dtype=torch.bfloat16, device=dev) * 0.3
        rpb = torch.randn(Heads, 2*KS-1, 2*KS-1, dtype=torch.float32, device=dev) * 0.1
        ref = ref_eager(q, k, v, rpb, KS)
        got = natten_2d_neighborhood_attn(q, k, v, rpb, KS)
        torch.npu.synchronize()
        diff = (got.float() - ref.float()).abs().max().item()
        ok = torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2)
        t_op = bench_us(lambda: natten_2d_neighborhood_attn(q, k, v, rpb, KS), warmup=4, iters=12)
        t_eg = bench_us(lambda: ref_eager(q, k, v, rpb, KS), warmup=2, iters=6)
        roof = roofline_us(B, H, W, Heads, D, KS)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:20s} | ok={ok} max={diff:.2e} | op={t_op:8.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
