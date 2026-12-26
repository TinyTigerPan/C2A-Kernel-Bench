import argparse, math, time, torch, torch_npu
from solution import inkling2_conv_mix

HBM_PEAK_BPS = 1.6e12

def ref_eager(x, cache, conv_weight, positions, seq_idx, slots, block_table, query_start,
              stream_offset, stream_width, conv_scale, residual, addend, conv_out,
              stack, last, queries, norm_weight, eps, norm_eps, out):
    T, D = x.shape
    if T == 0:
        return
    num_blocks, num_heads, block_size, head_dim = cache.shape
    valid = slots >= 0
    v_slots = slots[valid]
    vblk = v_slots // block_size
    voff = v_slots % block_size
    x_heads = x.view(T, num_heads, stream_width)
    cache[vblk, :, voff, stream_offset:stream_offset + stream_width] = x_heads[valid]

    t_idx = torch.arange(T, device=x.device)
    y = torch.zeros(T, D, dtype=torch.float32, device=x.device)
    cw = conv_weight.float()
    max_blk_idx = block_table.size(1) - 1
    for k in range(3):
        lag = 3 - k
        in_fwd = (t_idx - lag) >= query_start
        active = valid & (positions >= lag)
        fwd_idx = (t_idx - lag).clamp(min=0)
        fwd_val = x[fwd_idx].float()
        src_pos = (positions - lag).clamp(min=0)
        blk_i = (src_pos // block_size).clamp(max=max_blk_idx)
        pblk = block_table[seq_idx.long(), blk_i].long()
        poff = (src_pos % block_size).long()
        cache_val = cache[pblk, :, poff, stream_offset:stream_offset + stream_width].reshape(T, D).float()
        tap = torch.where(in_fwd.unsqueeze(-1), fwd_val, cache_val)
        tap = torch.where(active.unsqueeze(-1), tap, torch.zeros_like(tap))
        y = y + tap * cw[:, k]

    active_cur = (valid & (positions >= 0)).unsqueeze(-1)
    y = y + torch.where(active_cur, x.float() * cw[:, 3], torch.zeros_like(y))
    y = ((y + x.float()) * conv_scale).to(torch.bfloat16).float()
    if addend is not None:
        add_v = (residual.float() + addend.float()) if residual is not None else addend.float()
        y = (add_v + y).to(torch.bfloat16).float()
    conv_out.copy_(y.to(torch.bfloat16))
    if last is not None:
        y = last.float() + y

    S = torch.cat([stack.float(), y.unsqueeze(0)], dim=0)
    inv_rms = torch.rsqrt(S.pow(2).mean(dim=-1) + eps)
    dots = torch.einsum("ktd,qd->qkt", S, queries)
    logits = dots * inv_rms.unsqueeze(0)
    alpha = torch.softmax(logits, dim=1)
    weights = alpha * inv_rms.unsqueeze(0)
    mix = torch.einsum("qkt,ktd->qtd", weights, S)
    if norm_weight is not None:
        rstd = torch.rsqrt(mix.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        out.copy_((mix * rstd * norm_weight.float().unsqueeze(1)).to(torch.bfloat16))
    else:
        out.copy_(mix)

def make_case(T, D, Ns, Q, has_res, has_add, has_last, has_norm, is_decode, dev, seed=42):
    torch.manual_seed(seed)
    stream_width = 256
    num_heads = D // stream_width
    block_size = 16
    num_reqs = T if is_decode else max(1, T // 32)
    hist_blocks = num_reqs * 4 + 4
    write_blocks = (T + block_size - 1) // block_size + 2
    num_blocks = hist_blocks + write_blocks
    max_blocks = 16

    x = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5
    cache = torch.randn(num_blocks, num_heads, block_size, stream_width, dtype=torch.bfloat16, device=dev) * 0.5
    cw = torch.randn(D, 4, dtype=torch.bfloat16, device=dev) * 0.25
    # Historical blocks strictly in [0, hist_blocks), write slots strictly in [hist_blocks*bs, num_blocks*bs)
    block_table = torch.randint(0, hist_blocks, (num_reqs, max_blocks), dtype=torch.int32, device=dev)
    if is_decode:
        positions = torch.randint(4, 60, (T,), dtype=torch.int64, device=dev)
        seq_idx = torch.arange(T, dtype=torch.int32, device=dev)
        query_start = torch.arange(T, dtype=torch.int32, device=dev)
    else:
        chunk = max(1, T // num_reqs)
        seq_idx = (torch.arange(T, device=dev) // chunk).clamp(max=num_reqs - 1).to(torch.int32)
        query_start = (seq_idx * chunk).to(torch.int32)
        positions = (torch.arange(T, device=dev) - query_start.long()) + 8
    slots = torch.arange(T, dtype=torch.int64, device=dev) + hist_blocks * block_size

    res = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5 if has_res else None
    add = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.1 if has_add else None
    stack = torch.randn(Ns, T, D, dtype=torch.bfloat16, device=dev) * 0.5
    last = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5 if has_last else None
    queries = torch.randn(Q, D, dtype=torch.float32, device=dev) * 0.02
    nw = torch.randn(Q, D, dtype=torch.bfloat16, device=dev) if has_norm else None
    return x, cache, cw, positions, seq_idx, slots, block_table, query_start, 0, stream_width, 0.5, res, add, stack, last, queries, nw

def roofline_us(T, D, Ns, Q, has_res, has_add, has_last, has_norm, is_decode):
    # Minimal HBM traffic (1 read per tensor + cache writes + conv_out + out)
    # In decode, 3 historical taps read from cache per token; in chunked prefill ~3 per req
    cache_read_rows = 3 * T if is_decode else 3 * max(1, T // 32)
    bf16_rows = (1 + Ns + (1 if has_res else 0) + (1 if has_add else 0) + (1 if has_last else 0)
                 + 1 + 1) * T + cache_read_rows + (Q if has_norm else 0) + 4
    out_bytes = Q * T * D * (2.0 if has_norm else 4.0)
    q_bytes = Q * D * 4.0
    return ((bf16_rows * D * 2.0 + out_bytes + q_bytes) / HBM_PEAK_BPS) * 1e6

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
        ("prefill_64_D4608_S4_Q3",  64,  4608, 4, 3, True,  True, True,  True, False),
        ("prefill_256_D4608_S6_Q3", 256, 4608, 6, 3, True,  True, True,  True, False),
        ("prefill_512_D4608_S4_Q1", 512, 4608, 4, 1, False, True, False, True, False),
    ]
    if args.profile:
        args_t = make_case(256, 4608, 6, 3, True, True, True, True, False, dev)
        x, cache, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, stk, lst, q, nw = args_t
        co = torch.empty_like(x)
        out = torch.empty(3, 256, 4608, dtype=torch.bfloat16, device=dev)
        for _ in range(4):
            inkling2_conv_mix(x, cache, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co, stk, lst, q, nw, 1e-6, 1e-6, out)
        torch.npu.synchronize()
        return

    sps, haps = [], []
    for name, T, D, Ns, Q, hr, ha, hl, hn, is_dec in cases:
        x, c0, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, stk, lst, q, nw = make_case(T, D, Ns, Q, hr, ha, hl, hn, is_dec, dev)
        c_op, co_op = c0.clone(), torch.empty_like(x)
        out_op = torch.empty(Q, T, D, dtype=torch.bfloat16 if hn else torch.float32, device=dev)
        inkling2_conv_mix(x, c_op, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_op, stk, lst, q, nw, 1e-6, 1e-6, out_op)
        torch.npu.synchronize()
        c_ref, co_ref = c0.clone(), torch.empty_like(x)
        out_ref = torch.empty_like(out_op)
        ref_eager(x, c_ref, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_ref, stk, lst, q, nw, 1e-6, 1e-6, out_ref)
        do = (out_op.float() - out_ref.float()).abs().max().item()
        dco = (co_op.float() - co_ref.float()).abs().max().item()
        dc = (c_op.float() - c_ref.float()).abs().max().item()
        ok = (torch.allclose(out_op.float(), out_ref.float(), atol=3.5e-2, rtol=3.5e-2)
              and torch.allclose(co_op.float(), co_ref.float(), atol=3.5e-2, rtol=3.5e-2) and dc == 0.0)

        t_op = bench_us(lambda: inkling2_conv_mix(x, c_op, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_op, stk, lst, q, nw, 1e-6, 1e-6, out_op))
        t_eg = bench_us(lambda: ref_eager(x, c_ref, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_ref, stk, lst, q, nw, 1e-6, 1e-6, out_ref), warmup=4, iters=12)
        roof = roofline_us(T, D, Ns, Q, hr, ha, hl, hn, is_dec)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:26s} | ok={ok} o={do:.2e} co={dco:.2e} c={dc:.1e} | op={t_op:8.2f}us eager={t_eg:8.2f}us | {sp:6.2f}x | HAP={hap:5.1f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.1f}%")

if __name__ == "__main__":
    main()
