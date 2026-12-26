import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313e12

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
    banned = {"addmm", "bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quant_matmul", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "npu_weight_quant_batchmatmul", "scaled_dot_product_attention"}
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

def ref_eager(x, w_q4, scales):
    M, K = x.shape
    N = w_q4.shape[0]
    if M == 0:
        return torch.empty(0, N, dtype=torch.bfloat16, device=x.device)
    lo = (w_q4 & 0xF).to(torch.float32) - 8.0
    hi = ((w_q4 >> 4) & 0xF).to(torch.float32) - 8.0
    w_int = torch.stack([lo, hi], dim=-1).view(N, K // 128, 128)
    w_deq = (w_int * scales.float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)
    return torch.matmul(x, w_deq.t())

def roofline_us(M, N, K):
    total_bytes = M * K * 2.0 + N * (K / 2.0) + N * (K / 128.0) * 2.0 + M * N * 2.0
    flops = 2.0 * M * N * K
    return max(total_bytes / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def check_output(y_op, y_ref, M, N, expected_dev):
    if not isinstance(y_op, torch.Tensor):
        return False, {"error": f"expected Tensor, got {type(y_op).__name__}"}
    if y_op.shape != (M, N):
        return False, {"error": f"shape mismatch {tuple(y_op.shape)} != {(M, N)}"}
    if y_op.dtype != torch.bfloat16:
        return False, {"error": f"dtype mismatch {y_op.dtype} != torch.bfloat16"}
    if y_op.device != expected_dev:
        return False, {"error": f"device mismatch {y_op.device} != {expected_dev}"}
    if not torch.isfinite(y_op).all().item():
        return False, {"error": "non-finite values detected in output"}
    if M > 0 and N > 0:
        max_diff = (y_op.float() - y_ref.float()).abs().max().item()
        if not torch.allclose(y_op.float(), y_ref.float(), atol=4e-2, rtol=4e-2):
            return False, {"max_diff": max_diff}
        return True, {"max_diff": max_diff}
    return True, {"max_diff": 0.0}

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
        from solution import marlin_w4a16_dequant_gemm
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edge_specs = [
        ("edge_m0",         0,  64, 128),
        ("edge_m1_k128",    1,  16, 128),
        ("edge_m7_n19_k128",7,  19, 128),
        ("edge_m7_k256",    7,  64, 256),
        ("edge_m19_k384",  19, 128, 384),
    ]
    for ename, M, N, K in edge_specs:
        torch.manual_seed(601 + M + N)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
        w_q4 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
        scales = (torch.rand(N, K // 128, dtype=torch.bfloat16, device=dev) * 0.02 + 0.005)
        y_ref = ref_eager(x, w_q4, scales)
        y_op = marlin_w4a16_dequant_gemm(x, w_q4, scales)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref, M, N, dev)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, **info})
            return

    cases = [
        ("decode_m16_n4096_k4096",    16, 4096, 4096),
        ("decode_m64_n4096_k4096",    64, 4096, 4096),
        ("prefill_m512_n4096_k4096", 512, 4096, 4096),
        ("decode_m32_n8192_k2048",    32, 8192, 2048),
        ("prefill_m256_n8192_k4096", 256, 8192, 4096),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        x = torch.randn(M, K, dtype=torch.bfloat16, device=dev) * 0.5
        w_q4 = torch.randint(0, 256, (N, K // 2), dtype=torch.uint8, device=dev)
        scales = (torch.rand(N, K // 128, dtype=torch.bfloat16, device=dev) * 0.02 + 0.005)
        y_ref = ref_eager(x, w_q4, scales)
        y_op = marlin_w4a16_dequant_gemm(x, w_q4, scales)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref, M, N, dev)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, **info,
            })
            return

        t_op = bench_us(lambda: marlin_w4a16_dequant_gemm(x, w_q4, scales), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(x, w_q4, scales), warmup=5, iters=15)
        roof = roofline_us(M, N, K)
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
