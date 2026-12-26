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
    banned = {"bmm", "einsum", "exp", "log", "logsumexp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def ref_eager(split_out, split_lse):
    B, K, H, D = split_out.shape
    if B == 0:
        return torch.empty(0, H, D, dtype=split_out.dtype, device=split_out.device), torch.empty(0, H, dtype=torch.float32, device=split_lse.device)
    clean_lse = torch.where(torch.isinf(split_lse), torch.full_like(split_lse, float("-inf")), split_lse)
    max_lse = clean_lse.amax(dim=1)
    all_inf = torch.isinf(max_lse) & (max_lse < 0)
    safe_max = torch.where(all_inf, torch.zeros_like(max_lse), max_lse)
    w = torch.exp(clean_lse - safe_max.unsqueeze(1))
    w = torch.where(torch.isinf(clean_lse), torch.zeros_like(w), w)
    sum_w = w.sum(dim=1)
    safe_sum = torch.where(all_inf, torch.ones_like(sum_w), sum_w)
    merged_lse = torch.where(all_inf, torch.full_like(max_lse, float("-inf")), safe_max + torch.log(safe_sum))
    norm_w = w / safe_sum.unsqueeze(1)
    out = (split_out.float() * norm_w.unsqueeze(-1)).sum(dim=1)
    out = torch.where(all_inf.unsqueeze(-1), torch.zeros_like(out), out)
    return out.to(torch.bfloat16), merged_lse

def check_pair(o_op, l_op, o_ref, l_ref):
    if torch.isnan(o_op.float()).any() or torch.isnan(l_op).any():
        return False, "NaN detected"
    if not torch.allclose(o_op.float(), o_ref.float(), atol=2e-2, rtol=2e-2):
        return False, f"out max_diff={(o_op.float() - o_ref.float()).abs().max().item():.4e}"
    ref_inf = torch.isinf(l_ref) & (l_ref < 0)
    op_inf = torch.isinf(l_op) & (l_op < 0)
    if not torch.equal(ref_inf, op_inf):
        return False, "mismatch in -inf merged_lse mask"
    fin = ~ref_inf
    if fin.any():
        if not torch.allclose(l_op[fin], l_ref[fin], atol=1e-4, rtol=1e-4):
            return False, f"lse max_diff={(l_op[fin] - l_ref[fin]).abs().max().item():.4e}"
    return True, "ok"

def roofline_us(B, K, H, D):
    total_bytes = B * K * H * D * 2.0 + B * K * H * 4.0 + B * H * D * 2.0 + B * H * 4.0
    return (total_bytes / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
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
        from solution import mla_merge_attn_states
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edge_specs = [
        ("edge_b0",              0,  4,  8, 128, "none"),
        ("edge_partial_inf",     2,  4, 13, 128, "partial"),
        ("edge_all_inf_heads",   3,  4, 16, 128, "all_half"),
        ("edge_k16_d512_odd_h",  5, 16, 19, 512, "partial"),
    ]
    for ename, B, K, H, D, mode in edge_specs:
        torch.manual_seed(501 + B + H)
        so = torch.randn(B, K, H, D, dtype=torch.bfloat16, device=dev)
        sl = torch.randn(B, K, H, dtype=torch.float32, device=dev) * 2.0 + 3.0
        if B > 0 and mode == "partial":
            sl[:, 0, ::2] = float("-inf")
            sl[:, -1, 1::3] = float("-inf")
        elif B > 0 and mode == "all_half":
            sl[:, :, :H // 2] = float("-inf")
            sl[:, 1, H // 2:] = float("-inf")
        o_op, l_op = mla_merge_attn_states(so, sl)
        torch.npu.synchronize()
        if o_op.shape != (B, H, D) or l_op.shape != (B, H):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "bad_shape": str((o_op.shape, l_op.shape))})
            return
        if B > 0:
            o_ref, l_ref = ref_eager(so, sl)
            ok, msg = check_pair(o_op, l_op, o_ref, l_ref)
            if not ok:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                             {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": msg})
                return

    cases = [
        ("decode_b16_k8_h128_d128",  16,  8, 128, 128),
        ("decode_b64_k8_h128_d128",  64,  8, 128, 128),
        ("mla_b64_k16_h128_d512",    64, 16, 128, 512),
        ("decode_b32_k4_h128_d512",  32,  4, 128, 512),
        ("prefill_b256_k8_h64_d256", 256, 8,  64, 256),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, K, H, D) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        so = torch.randn(B, K, H, D, dtype=torch.bfloat16, device=dev)
        sl = torch.randn(B, K, H, dtype=torch.float32, device=dev) * 2.0 + 4.0
        o_ref, l_ref = ref_eager(so, sl)
        o_op, l_op = mla_merge_attn_states(so, sl)
        torch.npu.synchronize()
        ok, msg = check_pair(o_op, l_op, o_ref, l_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": msg})
            return

        t_op = bench_us(lambda: mla_merge_attn_states(so, sl), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(so, sl), warmup=5, iters=15)
        roof = roofline_us(B, K, H, D)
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
