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
    banned = {"amax", "clamp", "layer_norm", "mean", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "round", "rsqrt", "scaled_dot_product_attention"}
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

def ref_eager(x, residual, weight, eps=1e-6):
    x_res = (x.float() + residual.float()).to(torch.bfloat16)
    rms_inv = torch.rsqrt(x_res.float().pow(2).mean(dim=-1, keepdim=True) + eps)
    y = x_res.float() * rms_inv * weight.float()
    scale = y.abs().amax(dim=-1).clamp(min=1e-6) / 127.0
    q = torch.round(y / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale, x_res

def roofline_us(M, H):
    bytes_rw = 7.0 * M * H + 2.0 * H + 4.0 * M
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_outputs(q_op, s_op, xr_op, q_ref, s_ref, xr_ref, M, H):
    if tuple(q_op.shape) != (M, H) or q_op.dtype != torch.int8:
        return False, {"reason": f"bad q shape/dtype: {q_op.shape} {q_op.dtype}"}
    if tuple(s_op.shape) != (M,) or s_op.dtype != torch.float32:
        return False, {"reason": f"bad scale shape/dtype: {s_op.shape} {s_op.dtype}"}
    if tuple(xr_op.shape) != (M, H) or xr_op.dtype != torch.bfloat16:
        return False, {"reason": f"bad x_res shape/dtype: {xr_op.shape} {xr_op.dtype}"}
    if M == 0:
        return True, {}
    if not (torch.isfinite(s_op).all() and torch.isfinite(xr_op.float()).all()):
        return False, {"reason": "non-finite output"}
    dq_diff = (q_op.to(torch.int32) - q_ref.to(torch.int32)).abs()
    dq_max = dq_diff.max().item()
    dq_mean = dq_diff.float().mean().item()
    ds_max = (s_op.float() - s_ref.float()).abs().max().item()
    dxr_max = (xr_op.float() - xr_ref.float()).abs().max().item()
    ok = (
        dq_max <= 1
        and dq_mean < 0.02
        and torch.allclose(s_op.float(), s_ref.float(), atol=1e-4, rtol=1e-3)
        and torch.allclose(xr_op.float(), xr_ref.float(), atol=2e-2, rtol=2e-2)
    )
    return ok, {"dq_max": dq_max, "dq_mean": round(dq_mean, 6), "ds_max": ds_max, "dxr_max": dxr_max}

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import fused_add_rmsnorm_int8_quant
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_m0",        0, 2048, False),
        ("edge_m1_h128",   1,  128, False),
        ("edge_m17_h1536", 17, 1536, False),
        ("edge_all_zero",  8,  256, True),
    ]
    for ename, M, H, all_zero in edges:
        torch.manual_seed(101 + M + H)
        if all_zero:
            x = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
            r = torch.zeros(M, H, dtype=torch.bfloat16, device=dev)
        else:
            x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
            r = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        q_op, s_op, xr_op = fused_add_rmsnorm_int8_quant(x, r, w)
        torch.npu.synchronize()
        q_ref, s_ref, xr_ref = ref_eager(x, r, w) if M > 0 else (None, None, None)
        ok, info = check_outputs(q_op, s_op, xr_op, q_ref, s_ref, xr_ref, M, H)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, **info})
            return

    cases = [
        ("decode_m16_h4096",     16, 4096),
        ("small_m128_h2048",    128, 2048),
        ("prefill_m512_h4096",  512, 4096),
        ("prefill_m2048_h4096", 2048, 4096),
        ("prefill_m4096_h5120", 4096, 5120),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, H) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        x = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        r = torch.randn(M, H, dtype=torch.bfloat16, device=dev) * 0.5
        w = torch.randn(H, dtype=torch.bfloat16, device=dev) * 0.2 + 1.0
        q_ref, s_ref, xr_ref = ref_eager(x, r, w)
        q_op, s_op, xr_op = fused_add_rmsnorm_int8_quant(x, r, w)
        torch.npu.synchronize()
        ok, info = check_outputs(q_op, s_op, xr_op, q_ref, s_ref, xr_ref, M, H)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, **info})
            return
        t_op = bench_us(lambda: fused_add_rmsnorm_int8_quant(x, r, w), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(x, r, w), warmup=5, iters=15)
        roof = roofline_us(M, H)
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
