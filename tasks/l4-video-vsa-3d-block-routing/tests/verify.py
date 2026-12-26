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
    banned = {"argsort", "bmm", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_fusion_attention", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_prompt_flash_attention", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax", "sort", "topk"}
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

def ref_eager(q, k, v, topk_cuboids=8):
    B, H, T, Y, X, D = q.shape
    NT, NY, NX = T // 2, Y // 4, X // 4
    M = NT * NY * NX
    K_eff = min(topk_cuboids, M)
    def to_cub(x):
        return x.reshape(B * H, NT, 2, NY, 4, NX, 4, D).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(B * H, M, 32, D)
    qc, kc, vc = to_cub(q).float(), to_cub(k).float(), to_cub(v).float()
    qp, kp = qc.mean(dim=2), kc.mean(dim=2)
    scores = qp @ kp.transpose(-1, -2)
    topk = scores.argsort(dim=-1, descending=True, stable=True)[..., :K_eff]
    bh_idx = torch.arange(B * H, device=q.device)[:, None, None]
    k_sel = kc[bh_idx, topk].reshape(B * H, M, K_eff * 32, D)
    v_sel = vc[bh_idx, topk].reshape(B * H, M, K_eff * 32, D)
    logits = (qc @ k_sel.transpose(-1, -2)) / math.sqrt(D)
    probs = logits.softmax(dim=-1)
    out_c = (probs @ v_sel).reshape(B * H, NT, NY, NX, 2, 4, 4, D).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, H, T, Y, X, D)
    return out_c.to(torch.bfloat16).contiguous()

def roofline_us(B, H, T, Y, X, D, topk):
    M = (T // 2) * (Y // 4) * (X // 4)
    N = T * Y * X
    K_eff = min(topk, M)
    flops = 2.0 * B * H * M * M * D + 4.0 * B * H * N * (32 * K_eff) * D
    bytes_rw = 4.0 * B * H * N * D * 2.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_output(y_op, y_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.bfloat16:
        return False, f"shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
    a, b = y_op.float(), y_ref.float()
    rel_l2 = ((a - b).norm() / b.norm().clamp_min(1e-8)).item()
    ok_close = torch.allclose(a, b, atol=0.012, rtol=0.025)
    if not (ok_close and rel_l2 <= 0.008):
        return False, f"max_abs={(a-b).abs().max().item():.4e} rel_l2={rel_l2:.4e}"
    return True, f"rel_l2={rel_l2:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import forward
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, H, T, Y, X, topk, zero_q in [
        ("edge_single_cuboid", 1, 2, 2, 4, 4, 8, False),
        ("edge_zero_tie",      1, 2, 4, 8, 8, 4, True),
        ("edge_m_eq_k",        1, 2, 4, 8, 8, 8, False),
    ]:
        torch.manual_seed(910 + T * 10 + topk)
        q = (torch.randn(B, H, T, Y, X, 128, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        if zero_q: q.zero_()
        k = (torch.randn(B, H, T, Y, X, 128, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        v = (torch.randn(B, H, T, Y, X, 128, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        y_ref = ref_eager(q, k, v, topk)
        y_op = forward(q, k, v, topk)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("vsa_wan_4x16x16_k8",   1, 12,  4, 16, 16, 128,  8),
        ("vsa_wan_8x16x24_k8",   1, 12,  8, 16, 24, 128,  8),
        ("vsa_wan_8x24x32_k16",  1, 12,  8, 24, 32, 128, 16),
        ("vsa_wan_12x24x32_k16", 1, 12, 12, 24, 32, 128, 16),
        ("vsa_wan_16x24x32_k16", 1, 12, 16, 24, 32, 128, 16),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, T, Y, X, D, topk) in enumerate(cases):
        torch.manual_seed(3700 + idx)
        q = (torch.randn(B, H, T, Y, X, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        k = (torch.randn(B, H, T, Y, X, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        v = (torch.randn(B, H, T, Y, X, D, device=dev) * 0.5).to(torch.bfloat16).contiguous()
        y_ref = ref_eager(q, k, v, topk)
        y_op = forward(q, k, v, topk)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        iters_op = 5 if T * Y * X <= 6144 else 3
        iters_eg = 4 if T * Y * X <= 6144 else 2
        t_op = bench_us(lambda: forward(q, k, v, topk), warmup=1, iters=iters_op)
        t_eg = bench_us(lambda: ref_eager(q, k, v, topk), warmup=1, iters=iters_eg)
        roof = roofline_us(B, H, T, Y, X, D, topk)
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
