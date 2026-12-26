import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12

def write_result(reward_num: dict, details: dict):
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(reward_num, f, indent=2)
    with open("/logs/verifier/details.json", "w") as f:
        json.dump(details, f, indent=2)

def check_anti_cheat():
    import _c2a_anticheat as _c2a_ac
    sol_path = "/workspace/solution.py"
    if not os.path.exists(sol_path):
        return False, "solution.py missing"
    py_files = _c2a_ac.collect_imported_py(sol_path, "/workspace")
    banned = {"bmm", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "softmax"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.MatMult):
                return False, f"banned @ operator in {rel}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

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

def make_case(T, D, Ns, Q, has_res, has_add, has_last, has_norm, is_decode, dev, seed=42, has_invalid=False, pos_zero=False):
    torch.manual_seed(seed)
    stream_width = 256
    num_heads = D // stream_width
    block_size = 16
    num_reqs = max(1, T if is_decode else max(1, T // 32))
    hist_blocks = num_reqs * 4 + 4
    write_blocks = (T + block_size - 1) // block_size + 2
    num_blocks = hist_blocks + write_blocks
    max_blocks = 16

    x = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5
    cache = torch.randn(num_blocks, num_heads, block_size, stream_width, dtype=torch.bfloat16, device=dev) * 0.5
    cw = torch.randn(D, 4, dtype=torch.bfloat16, device=dev) * 0.25
    block_table = torch.randint(0, hist_blocks, (num_reqs, max_blocks), dtype=torch.int32, device=dev)
    if T == 0:
        positions = torch.empty(0, dtype=torch.int64, device=dev)
        seq_idx = torch.empty(0, dtype=torch.int32, device=dev)
        query_start = torch.empty(0, dtype=torch.int32, device=dev)
        slots = torch.empty(0, dtype=torch.int64, device=dev)
    else:
        if is_decode:
            positions = torch.randint(4, 60, (T,), dtype=torch.int64, device=dev)
            seq_idx = torch.arange(T, dtype=torch.int32, device=dev)
            query_start = torch.arange(T, dtype=torch.int32, device=dev)
        else:
            chunk = max(1, T // num_reqs)
            seq_idx = (torch.arange(T, device=dev) // chunk).clamp(max=num_reqs - 1).to(torch.int32)
            query_start = (seq_idx * chunk).to(torch.int32)
            positions = (torch.arange(T, device=dev) - query_start.long()) + (0 if pos_zero else 8)
        slots = torch.arange(T, dtype=torch.int64, device=dev) + hist_blocks * block_size
        if has_invalid and T >= 2:
            slots[0] = -1
            slots[-1] = -1

    res = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5 if has_res else None
    add = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.1 if has_add else None
    stack = torch.randn(Ns, T, D, dtype=torch.bfloat16, device=dev) * 0.5
    last = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5 if has_last else None
    queries = torch.randn(Q, D, dtype=torch.float32, device=dev) * 0.02
    nw = torch.randn(Q, D, dtype=torch.bfloat16, device=dev) if has_norm else None
    return x, cache, cw, positions, seq_idx, slots, block_table, query_start, 0, stream_width, 0.5, res, add, stack, last, queries, nw

def roofline_us(T, D, Ns, Q, has_res, has_add, has_last, has_norm, is_decode):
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
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import inkling2_conv_mix
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: T=0, T=1 decode, invalid slots=-1 + pos=0/1/2, raw fp32 output (norm_weight=None), bare (no res/add/last)
    edge_specs = [
        ("edge_t0",          0,  2304, 2, 1, True,  True,  True,  True,  False, False, False),
        ("edge_t1_dec",      1,  2304, 1, 1, True,  True,  True,  True,  True,  False, False),
        ("edge_invalid_p0",  9,  2304, 3, 3, False, False, False, True,  False, True,  True),
        ("edge_raw_fp32",    7,  4608, 2, 1, False, True,  False, False, False, False, False),
    ]
    for ename, T, D, Ns, Q, hr, ha, hl, hn, is_dec, inv, p0 in edge_specs:
        x, c0, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, stk, lst, q, nw = make_case(
            T, D, Ns, Q, hr, ha, hl, hn, is_dec, dev, seed=101 + T + Ns, has_invalid=inv, pos_zero=p0)
        c_op, co_op = c0.clone(), torch.full_like(x, float("nan"))
        out_op = torch.full((Q, T, D), float("nan"), dtype=torch.bfloat16 if hn else torch.float32, device=dev)
        inkling2_conv_mix(x, c_op, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_op, stk, lst, q, nw, 1e-6, 1e-6, out_op)
        torch.npu.synchronize()
        if T == 0:
            if not torch.equal(c_op, c0):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": "cache mutated on T=0",
                })
                return
        else:
            c_ref, co_ref = c0.clone(), torch.empty_like(x)
            out_ref = torch.empty_like(out_op)
            ref_eager(x, c_ref, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_ref, stk, lst, q, nw, 1e-6, 1e-6, out_ref)
            if not (torch.isfinite(out_op).all().item() and torch.isfinite(co_op).all().item()
                    and torch.allclose(out_op.float(), out_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                    and torch.allclose(co_op.float(), co_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                    and torch.equal(c_op, c_ref)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "diff_o": (out_op.float() - out_ref.float()).abs().max().item(),
                    "diff_co": (co_op.float() - co_ref.float()).abs().max().item(),
                    "diff_c": (c_op.float() - c_ref.float()).abs().max().item(),
                })
                return

    # Regression edges: valid slot=0 mixed with slot=-1, and stream_width=192 with non-zero stream_offset
    for reg_name, T, D, sw, hdim, soff, custom_slots in [
        ("edge_slot0_and_invalid", 6, 2304, 256, 256, 0, [-1, 0, -1, 1, -1, 16]),
        ("edge_sw192_offset32",    6, 2304, 192, 256, 32, [0, -1, 1, 2, -1, 3]),
    ]:
        torch.manual_seed(777 + sw + soff)
        num_heads = D // sw
        block_size = 16
        num_blocks = 8
        max_blocks = 8
        x = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5
        c0 = torch.randn(num_blocks, num_heads, block_size, hdim, dtype=torch.bfloat16, device=dev) * 0.5 + 1.0
        cw = torch.randn(D, 4, dtype=torch.bfloat16, device=dev) * 0.25
        # History blocks strictly in [2, num_blocks), disjoint from write slots in blocks 0..1
        bt = torch.randint(2, num_blocks, (T, max_blocks), dtype=torch.int32, device=dev)
        pos = torch.randint(4, 30, (T,), dtype=torch.int64, device=dev)
        seq = torch.arange(T, dtype=torch.int32, device=dev)
        qs = torch.arange(T, dtype=torch.int32, device=dev)
        sl = torch.tensor(custom_slots, dtype=torch.int64, device=dev)
        res = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5
        add = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.1
        stk = torch.randn(2, T, D, dtype=torch.bfloat16, device=dev) * 0.5
        lst = torch.randn(T, D, dtype=torch.bfloat16, device=dev) * 0.5
        q = torch.randn(1, D, dtype=torch.float32, device=dev) * 0.02
        nw = torch.randn(1, D, dtype=torch.bfloat16, device=dev)
        c_ref, co_ref = c0.clone(), torch.empty_like(x)
        out_ref = torch.empty((1, T, D), dtype=torch.bfloat16, device=dev)
        ref_eager(x, c_ref, cw, pos, seq, sl, bt, qs, soff, sw, 0.5, res, add, co_ref, stk, lst, q, nw, 1e-6, 1e-6, out_ref)
        c_op, co_op = c0.clone(), torch.full_like(x, float("nan"))
        out_op = torch.full((1, T, D), float("nan"), dtype=torch.bfloat16, device=dev)
        inkling2_conv_mix(x, c_op, cw, pos, seq, sl, bt, qs, soff, sw, 0.5, res, add, co_op, stk, lst, q, nw, 1e-6, 1e-6, out_op)
        torch.npu.synchronize()
        if not (torch.isfinite(out_op).all().item() and torch.isfinite(co_op).all().item()
                and torch.allclose(out_op.float(), out_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.allclose(co_op.float(), co_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.equal(c_op, c_ref)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": reg_name,
                "diff_o": (out_op.float() - out_ref.float()).abs().max().item(),
                "diff_co": (co_op.float() - co_ref.float()).abs().max().item(),
                "diff_c": (c_op.float() - c_ref.float()).abs().max().item(),
            })
            return

    cases = [
        ("decode_16_D4608_S4_Q1",   16,  4608, 4, 1, True,  True, True,  True, True),
        ("prefill_64_D4608_S4_Q3",  64,  4608, 4, 3, True,  True, True,  True, False),
        ("prefill_256_D4608_S6_Q3", 256, 4608, 6, 3, True,  True, True,  True, False),
        ("prefill_512_D4608_S4_Q1", 512, 4608, 4, 1, False, True, False, True, False),
        ("prefill_512_D2304_S8_Q3", 512, 2304, 8, 3, True,  True, True,  True, False),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, T, D, Ns, Q, hr, ha, hl, hn, is_dec) in enumerate(cases):
        x, c0, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, stk, lst, q, nw = make_case(
            T, D, Ns, Q, hr, ha, hl, hn, is_dec, dev, seed=2026 + idx)
        c_op, co_op = c0.clone(), torch.full_like(x, float("nan"))
        out_op = torch.full((Q, T, D), float("nan"), dtype=torch.bfloat16 if hn else torch.float32, device=dev)
        inkling2_conv_mix(x, c_op, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_op, stk, lst, q, nw, 1e-6, 1e-6, out_op)
        torch.npu.synchronize()
        c_ref, co_ref = c0.clone(), torch.empty_like(x)
        out_ref = torch.empty_like(out_op)
        ref_eager(x, c_ref, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_ref, stk, lst, q, nw, 1e-6, 1e-6, out_ref)
        if not (torch.allclose(out_op.float(), out_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.allclose(co_op.float(), co_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.equal(c_op, c_ref)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff_o": (out_op.float() - out_ref.float()).abs().max().item(),
                "diff_co": (co_op.float() - co_ref.float()).abs().max().item(),
                "diff_c": (c_op.float() - c_ref.float()).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: inkling2_conv_mix(x, c_op, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_op, stk, lst, q, nw, 1e-6, 1e-6, out_op), warmup=6, iters=20)
        t_eg = bench_us(lambda: ref_eager(x, c_ref, cw, pos, seq, sl, bt, qs, soff, sw, sc, res, add, co_ref, stk, lst, q, nw, 1e-6, 1e-6, out_ref), warmup=4, iters=12)
        roof = roofline_us(T, D, Ns, Q, hr, ha, hl, hn, is_dec)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
        })

    gm = lambda xs: math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / len(xs))
    gm_sp = round(gm(sps), 4)
    gm_hap = round(gm(haps), 2)
    gm_op = round(gm(ops), 3)
    gm_hr = round(gm(hratios), 4)
    import _c2a_anticheat as _c2a_ac
    _rt_ok, _rt_msg = _c2a_ac.check_runtime_invoked()
    if not _rt_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": _rt_msg})
        return
    write_result({
        "reward": gm_sp, "correctness": 1.0, "anti_cheat_pass": 1.0,
        "geomean_speedup_vs_eager": gm_sp, "geomean_hap_pct": gm_hap,
        "ascend_geomean_us": gm_op, "geomean_h100_over_ascend": gm_hr,
    }, {"anti_cheat_msg": ac_msg, "per_case": per_case})

if __name__ == "__main__":
    main()
