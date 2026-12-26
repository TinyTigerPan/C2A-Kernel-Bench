import argparse, math, time, torch, torch_npu
from solution import se3_ipa

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_eager(R, t, q_s, k_s, v_s, q_p, k_p, v_p, pair_bias, gamma, w_L=0.5773502691896257):
    B, H, N, C = q_s.shape
    R_e = R.unsqueeze(1)  # [B, 1, N, 3, 3]
    t_e = t.unsqueeze(1).unsqueeze(3)  # [B, 1, N, 1, 3]
    Q_p = torch.einsum("bhnij,bhnpj->bhnpi", R_e, q_p) + t_e
    K_p = torch.einsum("bhnij,bhnpj->bhnpi", R_e, k_p) + t_e
    V_p = torch.einsum("bhnij,bhnpj->bhnpi", R_e, v_p) + t_e

    scalar_logits = torch.matmul(q_s, k_s.transpose(-1, -2)) / math.sqrt(C)
    diff = Q_p.unsqueeze(3) - K_p.unsqueeze(2)  # [B, H, N, N, P_qk, 3]
    dist_sq = (diff * diff).sum(dim=(-1, -2))   # [B, H, N, N]
    logits = w_L * (scalar_logits + pair_bias - 0.5 * gamma.view(1, H, 1, 1) * dist_sq)
    alpha = torch.softmax(logits, dim=-1)

    out_s = torch.matmul(alpha, v_s)
    P_glob = torch.einsum("bhij,bhjpc->bhipc", alpha, V_p)
    delta = P_glob - t_e
    out_p = torch.einsum("bhnji,bhnpj->bhnpi", R_e, delta)
    out_p_norm = torch.sqrt((out_p * out_p).sum(dim=-1) + 1e-8)
    return out_s, out_p, out_p_norm

def make_ipa_inputs(B, H, N, C, P_qk, P_v, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = torch.randn((B, N, 3, 3), generator=g)
    Q, _ = torch.linalg.qr(A)
    det = torch.linalg.det(Q)
    Q[det < 0, :, 0] *= -1.0
    R = Q.to(dev).contiguous()
    t = (torch.randn((B, N, 3), generator=g) * 5.0).to(dev).contiguous()
    q_s = (torch.randn((B, H, N, C), generator=g) * 0.5).to(dev).contiguous()
    k_s = (torch.randn((B, H, N, C), generator=g) * 0.5).to(dev).contiguous()
    v_s = (torch.randn((B, H, N, C), generator=g) * 0.5).to(dev).contiguous()
    q_p = (torch.randn((B, H, N, P_qk, 3), generator=g) * 0.5).to(dev).contiguous()
    k_p = (torch.randn((B, H, N, P_qk, 3), generator=g) * 0.5).to(dev).contiguous()
    v_p = (torch.randn((B, H, N, P_v, 3), generator=g) * 0.5).to(dev).contiguous()
    pb = (torch.randn((B, H, N, N), generator=g) * 0.3).to(dev).contiguous()
    gamma = (torch.rand((H,), generator=g) * 0.15 + 0.05).to(dev).contiguous()
    return R, t, q_s, k_s, v_s, q_p, k_p, v_p, pb, gamma

def roofline_us(B, H, N, C, P_qk, P_v):
    bytes_rw = (
        B * N * 12 + 4 * B * H * N * C + B * H * N * (2 * P_qk + 2 * P_v) * 3
        + B * H * N * P_v + B * H * N * N + H
    ) * 4.0
    flops = B * H * N * N * (4 * C + 9 * P_qk + 6 * P_v + 6)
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
        ("ipa_b1_h8_n128",  1,  8, 128, 16, 4, 8),
        ("ipa_b2_h8_n192",  2,  8, 192, 16, 4, 8),
        ("ipa_b1_h12_n256", 1, 12, 256, 16, 4, 8),
    ]
    if args.profile:
        inps = make_ipa_inputs(1, 8, 128, 16, 4, 8, 42, dev)
        for _ in range(4): se3_ipa(*inps)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for idx, (name, B, H, N, C, Pqk, Pv) in enumerate(cases):
        inps = make_ipa_inputs(B, H, N, C, Pqk, Pv, 42 + idx, dev)
        os_r, op_r, on_r = ref_eager(*inps)
        os_o, op_o, on_o = se3_ipa(*inps)
        torch.npu.synchronize()
        ds = (os_o - os_r).abs().max().item()
        dp = (op_o - op_r).abs().max().item()
        dn = (on_o - on_r).abs().max().item()
        ok = (torch.allclose(os_o, os_r, atol=1e-3, rtol=1e-3)
              and torch.allclose(op_o, op_r, atol=1e-3, rtol=1e-3)
              and torch.allclose(on_o, on_r, atol=1e-3, rtol=1e-3))
        t_op = bench_us(lambda: se3_ipa(*inps))
        t_eg = bench_us(lambda: ref_eager(*inps), warmup=3, iters=8)
        roof = roofline_us(B, H, N, C, Pqk, Pv)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:20s} | ok={ok} ds={ds:.2e} dp={dp:.2e} dn={dn:.2e} | op={t_op:9.2f}us eager={t_eg:9.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
