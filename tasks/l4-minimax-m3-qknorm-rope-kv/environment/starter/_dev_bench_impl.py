import argparse, math, time, torch, torch_npu
from solution import minimax_m3_qknorm_rope_kv

HBM_PEAK_BPS = 1.6e12

def norm_and_partial_rope(x, w, cos, sin, rdim, eps):
    xf = x.float()
    rsig = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rsig * (1.0 + w.float())
    half = rdim // 2
    y0 = y[..., :half]
    y1 = y[..., half:rdim]
    o0 = y0 * cos - y1 * sin
    o1 = y1 * cos + y0 * sin
    return torch.cat([o0, o1, y[..., rdim:]], dim=-1).to(torch.bfloat16)

def ref_eager(qkv, q_nw, k_nw, iq_nw, ik_nw, cos_sin, pos, slots,
              q_out, iq_out, kc, vc, ikc, n_q, n_kv, n_iq, rdim, eps=1e-6):
    M = qkv.shape[0]
    if M == 0:
        return
    bs = kc.shape[2]
    total_h = n_q + 2 * n_kv + n_iq + 1
    x = qkv.view(M, total_h, 128)
    cs = cos_sin[pos].float()
    half = rdim // 2
    cos = cs[:, :half].unsqueeze(1)
    sin = cs[:, half:].unsqueeze(1)

    q = x[:, :n_q]
    k = x[:, n_q:n_q + n_kv]
    v = x[:, n_q + n_kv:n_q + 2 * n_kv]
    iq = x[:, n_q + 2 * n_kv:n_q + 2 * n_kv + n_iq]
    ik = x[:, n_q + 2 * n_kv + n_iq:n_q + 2 * n_kv + n_iq + 1]

    q_out.copy_(norm_and_partial_rope(q, q_nw, cos, sin, rdim, eps))
    iq_out.copy_(norm_and_partial_rope(iq, iq_nw, cos, sin, rdim, eps))
    valid = slots >= 0
    if valid.any():
        sl = slots[valid]
        blk = sl // bs
        off = sl % bs
        k_v = norm_and_partial_rope(k[valid], k_nw, cos[valid], sin[valid], rdim, eps)
        ik_v = norm_and_partial_rope(ik[valid], ik_nw, cos[valid], sin[valid], rdim, eps).squeeze(1)
        kc[blk, :, off, :] = k_v
        vc[blk, :, off, :] = v[valid]
        ikc[blk, off, :] = ik_v

def roofline_us(M, nq, nkv, niq, rdim, valid_slots):
    total_h = nq + 2 * nkv + niq + 1
    b = (M * total_h * 128 + 4 * 128 + M * rdim + M * (nq + niq) * 128 + valid_slots * (2 * nkv + 1) * 128) * 2.0 + M * 16.0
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
        ("decode_m64_q64_kv8_iq16_r64",    64, 64, 8, 16, 64, 16, 0.0),
        ("prefill_m512_q64_kv8_iq16_r64", 512, 64, 8, 16, 64, 16, 0.0),
        ("prefill_m2048_q32_kv8_iq8_r64",2048, 32, 8,  8, 64, 64, 0.0),
    ]
    if args.profile:
        M, nq, nkv, niq, rdim, bs = 512, 64, 8, 16, 64, 16
        nb = (M + bs - 1) // bs + 4
        qkv = torch.randn(M, (nq + 2 * nkv + niq + 1) * 128, dtype=torch.bfloat16, device=dev) * 0.5
        nw = [torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1 for _ in range(4)]
        th = torch.randn(4096, rdim // 2, dtype=torch.float32, device=dev)
        cs = torch.cat([torch.cos(th), torch.sin(th)], dim=-1).to(torch.bfloat16).contiguous()
        pos = torch.randint(0, 4096, (M,), dtype=torch.int64, device=dev)
        sl = torch.randperm(nb * bs, device=dev)[:M].to(torch.int64)
        qo = torch.empty(M, nq, 128, dtype=torch.bfloat16, device=dev)
        iqo = torch.empty(M, niq, 128, dtype=torch.bfloat16, device=dev)
        kc = torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev)
        vc = torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev)
        ikc = torch.zeros(nb, bs, 128, dtype=torch.bfloat16, device=dev)
        for _ in range(5):
            minimax_m3_qknorm_rope_kv(qkv, nw[0], nw[1], nw[2], nw[3], cs, pos, sl, qo, iqo, kc, vc, ikc, nq, nkv, niq, rdim)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for i, (name, M, nq, nkv, niq, rdim, bs, pad_r) in enumerate(cases):
        torch.manual_seed(5000 + i)
        nb = (M + bs - 1) // bs + 4
        qkv = torch.randn(M, (nq + 2 * nkv + niq + 1) * 128, dtype=torch.bfloat16, device=dev) * 0.5
        q_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        k_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        iq_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        ik_nw = torch.randn(128, dtype=torch.bfloat16, device=dev) * 0.1
        th = torch.randn(4096, rdim // 2, dtype=torch.float32, device=dev)
        cs = torch.cat([torch.cos(th), torch.sin(th)], dim=-1).to(torch.bfloat16).contiguous()
        pos = torch.randint(0, 4096, (M,), dtype=torch.int64, device=dev)
        sl = torch.randperm(nb * bs, device=dev)[:M].to(torch.int64)
        if pad_r > 0:
            sl[torch.rand(M, device=dev) < pad_r] = -1

        qo_r, qo_o = torch.empty(M, nq, 128, dtype=torch.bfloat16, device=dev), torch.empty(M, nq, 128, dtype=torch.bfloat16, device=dev)
        iqo_r, iqo_o = torch.empty(M, niq, 128, dtype=torch.bfloat16, device=dev), torch.empty(M, niq, 128, dtype=torch.bfloat16, device=dev)
        kc_r, kc_o = torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev), torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev)
        vc_r, vc_o = torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev), torch.zeros(nb, nkv, bs, 128, dtype=torch.bfloat16, device=dev)
        ikc_r, ikc_o = torch.zeros(nb, bs, 128, dtype=torch.bfloat16, device=dev), torch.zeros(nb, bs, 128, dtype=torch.bfloat16, device=dev)

        ref_eager(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_r, iqo_r, kc_r, vc_r, ikc_r, nq, nkv, niq, rdim)
        minimax_m3_qknorm_rope_kv(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_o, iqo_o, kc_o, vc_o, ikc_o, nq, nkv, niq, rdim)
        torch.npu.synchronize()
        ok = (torch.allclose(qo_o.float(), qo_r.float(), atol=2.5e-2, rtol=2.5e-2)
              and torch.allclose(iqo_o.float(), iqo_r.float(), atol=2.5e-2, rtol=2.5e-2)
              and torch.allclose(kc_o.float(), kc_r.float(), atol=2.5e-2, rtol=2.5e-2)
              and torch.equal(vc_o, vc_r)
              and torch.allclose(ikc_o.float(), ikc_r.float(), atol=2.5e-2, rtol=2.5e-2))

        t_op = bench_us(lambda: minimax_m3_qknorm_rope_kv(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_o, iqo_o, kc_o, vc_o, ikc_o, nq, nkv, niq, rdim))
        t_eg = bench_us(lambda: ref_eager(qkv, q_nw, k_nw, iq_nw, ik_nw, cs, pos, sl, qo_r, iqo_r, kc_r, vc_r, ikc_r, nq, nkv, niq, rdim), warmup=5, iters=15)
        vs = int((sl >= 0).sum().item())
        roof = roofline_us(M, nq, nkv, niq, rdim, vs)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:28s} | ok={ok} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
