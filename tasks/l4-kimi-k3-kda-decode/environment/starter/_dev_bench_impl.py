import argparse, math, time, torch, torch_npu
import torch.nn.functional as F
from solution import kimi_k3_kda_decode

HBM_PEAK_BPS = 1.6e12
SCALE = 0.08838834764831845

def ref_eager(x, weight, bias, conv_state, raw_g, raw_beta, a_log, dt_bias,
              state_indices, state, out, lower_bound=None, output_gate=None, norm_weight=None, norm_eps=1e-6):
    B = x.size(0)
    D_tot = x.size(1) // 3
    H = D_tot // 128
    idx = state_indices.long()
    cs_sel = conv_state[idx]
    x3 = x.view(B, 3, D_tot)
    cs3 = cs_sel.view(B, 3, 3, D_tot)
    acc = (cs3[:, 0].float() * weight[:, 0] +
           cs3[:, 1].float() * weight[:, 1] +
           cs3[:, 2].float() * weight[:, 2] +
           x3.float() * weight[:, 3])
    if bias is not None:
        acc = acc + bias.view(1, 3, D_tot)
    conv_state[idx] = torch.cat([cs_sel[:, 1:, :], x.unsqueeze(1)], dim=1)

    qkv = F.silu(acc)
    q = qkv[:, 0].view(B, H, 128)
    k = qkv[:, 1].view(B, H, 128)
    v = qkv[:, 2].view(B, H, 128)
    q = q * torch.rsqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * SCALE
    k = k * torch.rsqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)

    exp_a = torch.exp(a_log).view(1, H, 1)
    g_raw = raw_g[0].float() + dt_bias.view(1, H, 128)
    if lower_bound is not None:
        decay = torch.exp(lower_bound * torch.sigmoid(exp_a * g_raw))
    else:
        decay = torch.exp(-exp_a * F.softplus(g_raw))
    beta = torch.sigmoid(raw_beta[0].float()).unsqueeze(-1)

    S = state[idx] * decay.unsqueeze(2)
    pred_v = (S * k.unsqueeze(2)).sum(dim=-1)
    delta_v = (v - pred_v) * beta
    S = S + delta_v.unsqueeze(-1) * k.unsqueeze(2)
    state[idx] = S
    o = (S * q.unsqueeze(2)).sum(dim=-1)

    if output_gate is not None and norm_weight is not None:
        rstd = torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        gate = torch.sigmoid(output_gate[0].float())
        o = o * rstd * norm_weight.view(1, 1, 128) * gate
    out[0].copy_(o.to(torch.bfloat16))

def roofline_us(B, H, has_bias, has_onorm):
    D_tot = H * 128
    # Dominant: state read+write (2 * B * H * 128 * 128 * 4B)
    state_b = 2.0 * B * H * 128 * 128 * 4.0
    # x (read), conv_state (read+write 3 taps), raw_g, out, optional output_gate
    bf16_b = (B * 3 * D_tot + 2 * B * 3 * 3 * D_tot + B * D_tot + B * D_tot + (B * D_tot if has_onorm else 0)) * 2.0
    fp32_b = (3 * 4 * D_tot + (3 * D_tot if has_bias else 0) + D_tot + H + (128 if has_onorm else 0)) * 4.0
    return ((state_b + bf16_b + fp32_b) / HBM_PEAK_BPS) * 1e6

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
        ("decode_b8_H48_onorm",     8,  48, True, True, None),
        ("decode_b32_H48_onorm",    32, 48, True, True, None),
        ("decode_b64_H48_onorm_lb", 64, 48, True, True, -5.0),
    ]
    if args.profile:
        B, H = 32, 48
        D_tot = H * 128
        x = torch.randn(B, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(3, 4, D_tot, dtype=torch.float32, device=dev) * 0.25
        b = torch.randn(3 * D_tot, dtype=torch.float32, device=dev) * 0.1
        cs = torch.randn(B + 4, 3, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        rg = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev) * 0.5
        rb = torch.randn(1, B, H, dtype=torch.bfloat16, device=dev) * 0.5
        al = torch.randn(H, dtype=torch.float32, device=dev) * 0.5 - 1.0
        dtb = torch.randn(D_tot, dtype=torch.float32, device=dev) * 0.2
        si = torch.arange(B, dtype=torch.int32, device=dev)
        st = torch.randn(B + 4, H, 128, 128, dtype=torch.float32, device=dev) * 0.05
        out = torch.empty(1, B, H, 128, dtype=torch.bfloat16, device=dev)
        og = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev)
        nw = torch.randn(128, dtype=torch.float32, device=dev)
        for _ in range(5):
            kimi_k3_kda_decode(x, w, b, cs, rg, rb, al, dtb, si, st, out, None, og, nw, 1e-6)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, B, H, hb, ho, lb in cases:
        torch.manual_seed(42)
        D_tot = H * 128
        slots = B + 4
        x = torch.randn(B, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(3, 4, D_tot, dtype=torch.float32, device=dev) * 0.25
        b = torch.randn(3 * D_tot, dtype=torch.float32, device=dev) * 0.1 if hb else None
        cs0 = torch.randn(slots, 3, 3 * D_tot, dtype=torch.bfloat16, device=dev) * 0.5
        rg = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev) * 0.5
        rb = torch.randn(1, B, H, dtype=torch.bfloat16, device=dev) * 0.5
        al = torch.randn(H, dtype=torch.float32, device=dev) * 0.5 - 1.0
        dtb = torch.randn(D_tot, dtype=torch.float32, device=dev) * 0.2
        si = torch.arange(B, dtype=torch.int32, device=dev)
        st0 = torch.randn(slots, H, 128, 128, dtype=torch.float32, device=dev) * 0.05
        og = torch.randn(1, B, H, 128, dtype=torch.bfloat16, device=dev) if ho else None
        nw = torch.randn(128, dtype=torch.float32, device=dev) if ho else None

        cs_op, st_op, o_op = cs0.clone(), st0.clone(), torch.empty(1, B, H, 128, dtype=torch.bfloat16, device=dev)
        kimi_k3_kda_decode(x, w, b, cs_op, rg, rb, al, dtb, si, st_op, o_op, lb, og, nw, 1e-6)
        torch.npu.synchronize()
        cs_ref, st_ref, o_ref = cs0.clone(), st0.clone(), torch.empty_like(o_op)
        ref_eager(x, w, b, cs_ref, rg, rb, al, dtb, si, st_ref, o_ref, lb, og, nw, 1e-6)
        do = (o_op.float() - o_ref.float()).abs().max().item()
        ds = (st_op - st_ref).abs().max().item()
        dcs = (cs_op.float() - cs_ref.float()).abs().max().item()
        ok = (torch.allclose(o_op.float(), o_ref.float(), atol=3.5e-2, rtol=3.5e-2)
              and torch.allclose(st_op, st_ref, atol=5e-3, rtol=5e-3) and dcs == 0.0)

        t_op = bench_us(lambda: kimi_k3_kda_decode(x, w, b, cs_op, rg, rb, al, dtb, si, st_op, o_op, lb, og, nw, 1e-6))
        t_eg = bench_us(lambda: ref_eager(x, w, b, cs_ref, rg, rb, al, dtb, si, st_ref, o_ref, lb, og, nw, 1e-6), warmup=4, iters=12)
        roof = roofline_us(B, H, hb, ho)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} o={do:.2e} s={ds:.2e} cs={dcs:.1e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
