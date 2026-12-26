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
    banned = {"layer_norm", "mean", "norm", "normalize", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_layer_norm", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention"}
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

def ref_eager(q, k, q_weight, k_weight, scale, eps=1e-6):
    qf = q.float()
    kf = k.float()
    q_inv = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
    k_inv = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    q_out = (qf * q_inv * (q_weight.float() * scale)).to(torch.bfloat16)
    k_out = (kf * k_inv * k_weight.float()).to(torch.bfloat16)
    return q_out, k_out

def roofline_us(M, Hq, Hk, D):
    bytes_rw = 4.0 * M * (Hq + Hk) * D + 4.0 * D
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_outputs(qo_op, ko_op, qo_ref, ko_ref, M, Hq, Hk, D):
    if tuple(qo_op.shape) != (M, Hq, D) or qo_op.dtype != torch.bfloat16:
        return False, {"reason": f"bad q_out shape/dtype: {qo_op.shape} {qo_op.dtype}"}
    if tuple(ko_op.shape) != (M, Hk, D) or ko_op.dtype != torch.bfloat16:
        return False, {"reason": f"bad k_out shape/dtype: {ko_op.shape} {ko_op.dtype}"}
    if M == 0:
        return True, {}
    if not (torch.isfinite(qo_op.float()).all() and torch.isfinite(ko_op.float()).all()):
        return False, {"reason": "non-finite output"}
    dq = (qo_op.float() - qo_ref.float()).abs().max().item()
    dk = (ko_op.float() - ko_ref.float()).abs().max().item()
    ok = (
        torch.allclose(qo_op.float(), qo_ref.float(), atol=2.5e-2, rtol=2.5e-2)
        and torch.allclose(ko_op.float(), ko_ref.float(), atol=2.5e-2, rtol=2.5e-2)
    )
    return ok, {"dq": dq, "dk": dk}

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import fused_qk_rmsnorm_scale
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_m0",       0, 32, 8, 128),
        ("edge_m1",       1, 16, 4, 128),
        ("edge_m17_d64", 17, 12, 4,  64),
    ]
    for ename, M, Hq, Hk, D in edges:
        torch.manual_seed(101 + M + D)
        q = torch.randn(M, Hq, D, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(M, Hk, D, dtype=torch.bfloat16, device=dev) * 0.5
        qw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        kw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        sc = 1.0 / math.sqrt(D)
        qo_op, ko_op = fused_qk_rmsnorm_scale(q, k, qw, kw, sc)
        torch.npu.synchronize()
        qo_ref, ko_ref = ref_eager(q, k, qw, kw, sc) if M > 0 else (None, None)
        ok, info = check_outputs(qo_op, ko_op, qo_ref, ko_ref, M, Hq, Hk, D)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, **info})
            return

    cases = [
        ("decode_m16_q32_k8_d128",    16, 32, 8, 128),
        ("small_m128_q32_k8_d128",   128, 32, 8, 128),
        ("prefill_m512_q64_k8_d128", 512, 64, 8, 128),
        ("prefill_m2048_q32_k8_d128", 2048, 32, 8, 128),
        ("gemma3_m1024_q32_k8_d256", 1024, 32, 8, 256),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, Hq, Hk, D) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        q = torch.randn(M, Hq, D, dtype=torch.bfloat16, device=dev) * 0.5
        k = torch.randn(M, Hk, D, dtype=torch.bfloat16, device=dev) * 0.5
        qw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        kw = torch.randn(D, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        sc = 1.0 / math.sqrt(D)
        qo_ref, ko_ref = ref_eager(q, k, qw, kw, sc)
        qo_op, ko_op = fused_qk_rmsnorm_scale(q, k, qw, kw, sc)
        torch.npu.synchronize()
        ok, info = check_outputs(qo_op, ko_op, qo_ref, ko_ref, M, Hq, Hk, D)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, **info})
            return
        t_op = bench_us(lambda: fused_qk_rmsnorm_scale(q, k, qw, kw, sc), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(q, k, qw, kw, sc), warmup=5, iters=15)
        roof = roofline_us(M, Hq, Hk, D)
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
