import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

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
    banned = {"bmm", "einsum", "exp", "logsumexp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def make_inputs(B, H_q, H_kv, S_ctx, T_tree, D=128, seed=42, dev=None):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H_q, T_tree, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    k_ctx = (torch.randn(B, H_kv, S_ctx, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    v_ctx = (torch.randn(B, H_kv, S_ctx, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    k_tree = (torch.randn(B, H_kv, T_tree, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    v_tree = (torch.randn(B, H_kv, T_tree, D, generator=g) * 0.5).to(torch.bfloat16).to(dev).contiguous()
    n_words = (T_tree + 31) // 32
    bits = torch.zeros((B, T_tree, n_words), dtype=torch.int32)
    for b in range(B):
        parents = [0]
        for i in range(1, T_tree):
            lo = max(0, i - 6)
            parents.append(int(torch.randint(lo, i, (1,), generator=g).item()))
        for i in range(T_tree):
            cur = i
            while True:
                bits[b, i, cur >> 5] |= (1 << (cur & 31))
                if cur == 0: break
                cur = parents[cur]
    sm_scale = 1.0 / math.sqrt(D)
    return q, k_ctx, v_ctx, k_tree, v_tree, bits.to(dev).contiguous(), sm_scale

def ref_eager(q, k_ctx, v_ctx, k_tree, v_tree, tree_mask_bits, sm_scale):
    B, H_q, T_tree, D = q.shape
    H_kv, S_ctx = k_ctx.shape[1], k_ctx.shape[2]
    gqa = H_q // H_kv
    j = torch.arange(T_tree, dtype=torch.int64, device=q.device)
    words = tree_mask_bits[:, :, j // 32].to(torch.int64)
    words_u = torch.where(words < 0, words + 4294967296, words)
    pow2 = torch.tensor([1 << (k & 31) for k in range(T_tree)], dtype=torch.int64, device=q.device)
    tmask = (torch.div(words_u, pow2, rounding_mode="floor") % 2) != 0
    k_all = torch.cat([k_ctx, k_tree], dim=2).float().repeat_interleave(gqa, dim=1)
    v_all = torch.cat([v_ctx, v_tree], dim=2).float().repeat_interleave(gqa, dim=1)
    scores = torch.matmul(q.float(), k_all.transpose(-1, -2)) * sm_scale
    full_mask = torch.cat([torch.ones((B, T_tree, S_ctx), dtype=torch.bool, device=q.device), tmask], dim=-1)
    probs = torch.softmax(scores.masked_fill(~full_mask.unsqueeze(1), -float("inf")), dim=-1)
    return torch.matmul(probs, v_all).to(torch.bfloat16).contiguous()

def check_output(y_op, y_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.bfloat16:
        return False, f"shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
    a, b = y_op.float(), y_ref.float()
    rel = ((a - b).norm() / b.norm().clamp_min(1e-8)).item()
    ok = torch.allclose(a, b, atol=1.5e-2, rtol=1.5e-2) and rel <= 5.0e-3
    if not ok:
        return False, f"max_abs={(a-b).abs().max().item():.3e} rel_l2={rel:.3e}"
    return True, f"rel_l2={rel:.2e}"

def roofline_us(B, H_q, H_kv, S_ctx, T_tree, D=128):
    bytes_rw = (2 * B * H_q * T_tree * D + 2 * B * H_kv * (S_ctx + T_tree) * D) * 2.0
    flops = 4.0 * B * H_q * T_tree * (S_ctx + T_tree) * D
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=8):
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
        from solution import speculative_tree_verify_attn
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, S_ctx, T_tree in [
        ("edge_zero_ctx_t19", 2,  0, 19),
        ("edge_3word_t65",    2, 37, 65),
    ]:
        inp = make_inputs(B, 16, 4, S_ctx, T_tree, seed=720 + T_tree, dev=dev)
        y_r = ref_eager(*inp)
        y_o = speculative_tree_verify_attn(*inp)
        torch.npu.synchronize()
        ok, info = check_output(y_o, y_r)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("spec_b2_ctx512_t32",  2, 32, 8,  512, 32),
        ("spec_b4_ctx1024_t32", 4, 32, 8, 1024, 32),
        ("spec_b4_ctx2048_t64", 4, 32, 8, 2048, 64),
        ("spec_b8_ctx2048_t64", 8, 32, 8, 2048, 64),
        ("spec_b4_ctx4096_t64", 4, 32, 8, 4096, 64),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H_q, H_kv, S_ctx, T_tree) in enumerate(cases):
        inp = make_inputs(B, H_q, H_kv, S_ctx, T_tree, seed=300 + idx, dev=dev)
        y_r = ref_eager(*inp)
        y_o = speculative_tree_verify_attn(*inp)
        torch.npu.synchronize()
        ok, info = check_output(y_o, y_r)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        iters_op = 6 if S_ctx <= 2048 else 4
        iters_eg = 4 if S_ctx <= 2048 else 3
        t_op = bench_us(lambda: speculative_tree_verify_attn(*inp), warmup=2, iters=iters_op)
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=1, iters=iters_eg)
        roof = roofline_us(B, H_q, H_kv, S_ctx, T_tree)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "accuracy": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
        })

    gm = lambda xs: math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / len(xs))
    gm_sp, gm_hap, gm_op, gm_hr = round(gm(sps), 4), round(gm(haps), 2), round(gm(ops), 3), round(gm(hratios), 4)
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
