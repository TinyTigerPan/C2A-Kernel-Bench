import argparse, math, time, torch, torch_npu
from solution import kimi_k3_attn_res

H = 7168
HBM_PEAK_BPS = 1.6e12

def ref_eager(prefix, delta, blocks, norm_w, qk_w, out_norm_w, num_blocks, write_idx=-1, eps=1e-6, out_eps=1e-6):
    p = (prefix + delta) if delta is not None else prefix
    if delta is not None:
        prefix.copy_(p)
    if write_idx >= 0:
        blocks[:, write_idx, :].copy_(p)
    if num_blocks > 0:
        V = torch.cat([blocks[:, :num_blocks, :], p.unsqueeze(1)], dim=1).float()
    else:
        V = p.unsqueeze(1).float()
    Q = qk_w.float() * norm_w.float()
    rsig = torch.rsqrt(V.pow(2).mean(dim=-1) + eps)
    logits = (V * Q).sum(dim=-1) * rsig
    alpha = torch.softmax(logits, dim=-1)
    y = (alpha.unsqueeze(-1) * V).sum(dim=1)
    if out_norm_w is not None:
        y = y * torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + out_eps) * out_norm_w.float()
    return y.to(torch.bfloat16)

def roofline_us(M, num_blocks, has_delta, has_out_norm, write_idx):
    N = num_blocks + 1
    # Read: N*M*H (blocks + prefix) + has_delta*M*H + (2 + has_out_norm)*H
    # Write: M*H (out) + has_delta*M*H (prefix) + (write_idx>=0)*M*H (blocks)
    elems = (N + (1 if has_delta else 0) + 1 + (1 if has_delta else 0) + (1 if write_idx >= 0 else 0)) * M * H + (2 + (1 if has_out_norm else 0)) * H
    return (elems * 2.0 / HBM_PEAK_BPS) * 1e6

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
        ("decode_64_nb8_outnorm",    64,   8, True, True, -1),
        ("prefill_512_nb8_outnorm",  512,  8, True, True, -1),
        ("prefill_2048_nb8_outnorm", 2048, 8, True, True, -1),
    ]
    if args.profile:
        M, nb, hd, hon, wi = 512, 8, True, True, -1
        prefix = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        delta = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.1
        blocks = torch.randn(M, 8, H, dtype=torch.bfloat16, device=dev) * 0.5
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)
        qkw = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.02
        onw = torch.randn(H, dtype=torch.bfloat16, device=dev)
        out = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            kimi_k3_attn_res(prefix.clone(), delta, blocks, nw, qkw, onw, out, nb, wi)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, M, nb, hd, hon, wi in cases:
        torch.manual_seed(42)
        p0 = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        delta = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.1 if hd else None
        b0 = torch.randn(M, 8, H, dtype=torch.bfloat16, device=dev) * 0.5
        nw = torch.randn(H, dtype=torch.bfloat16, device=dev)
        qkw = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.02
        onw = torch.randn(H, dtype=torch.bfloat16, device=dev) if hon else None

        p_ref, b_ref = p0.clone(), b0.clone()
        y_ref = ref_eager(p_ref, delta, b_ref, nw, qkw, onw, nb, wi)

        p_op, b_op = p0.clone(), b0.clone()
        y_op = torch.empty(M, H, dtype=torch.bfloat16, device=dev)
        kimi_k3_attn_res(p_op, delta, b_op, nw, qkw, onw, y_op, nb, wi)
        torch.npu.synchronize()

        diff_y = (y_op.float() - y_ref.float()).abs().max().item()
        diff_p = (p_op.float() - p_ref.float()).abs().max().item()
        diff_b = (b_op.float() - b_ref.float()).abs().max().item()
        ok = torch.allclose(y_op.float(), y_ref.float(), atol=3.5e-2, rtol=3.5e-2) and diff_p <= 2e-2 and diff_b <= 2e-2

        # Bench (note: pass non-growing prefix by reusing same tensor with small delta=0 or fresh buffer; for timing, prefix += delta is identical compute)
        p_t = p0.clone()
        d_t = torch.zeros_like(delta) if delta is not None else None
        b_t = b0.clone()
        t_op = bench_us(lambda: kimi_k3_attn_res(p_t, d_t, b_t, nw, qkw, onw, y_op, nb, wi), warmup=8, iters=25)
        t_eg = bench_us(lambda: ref_eager(p_t, d_t, b_t, nw, qkw, onw, nb, wi), warmup=5, iters=15)
        roof = roofline_us(M, nb, hd, hon, wi)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} y={diff_y:.2e} p={diff_p:.2e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
