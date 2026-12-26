import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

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
    banned = {"bmm", "cdist", "einsum", "logsumexp", "matmul", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def ref_eager(x, y, gamma=1.0):
    B, N, D = x.shape
    M = y.shape[1]
    dmat = (x.unsqueeze(2) - y.unsqueeze(1)).pow(2).sum(dim=-1)
    inf = float("inf")
    R = torch.full((B, N + 1, M + 1), inf, dtype=torch.float32, device=x.device)
    R[:, 0, 0] = 0.0
    for p in range(2, N + M + 1):
        i_min = max(1, p - M)
        i_max = min(N, p - 1)
        ii = torch.arange(i_min, i_max + 1, device=x.device)
        jj = p - ii
        r0 = R[:, ii - 1, jj - 1]
        r1 = R[:, ii - 1, jj]
        r2 = R[:, ii, jj - 1]
        vals = torch.stack([r0, r1, r2], dim=-1)
        m = vals.min(dim=-1).values
        s = m - gamma * torch.log(torch.exp((m.unsqueeze(-1) - vals) / gamma).sum(dim=-1))
        R[:, ii, jj] = dmat[:, ii - 1, jj - 1] + s
    return R[:, N, M].contiguous()

def roofline_us(B, N, M, D):
    bytes_rw = B * (N * D + M * D + 1) * 4.0
    flops = B * N * M * (3.0 * D + 16.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_output(y_op, y_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.float32 or y_op.device != y_ref.device:
        return False, f"shape/dtype/device mismatch: {y_op.shape} {y_op.dtype} {y_op.device}"
    if not y_op.is_contiguous():
        return False, "output must be contiguous"
    if not torch.isfinite(y_op).all().item():
        return False, "non-finite output"
    rel_l2 = ((y_op - y_ref).norm() / y_ref.norm().clamp_min(1e-8)).item()
    ok = torch.allclose(y_op, y_ref, atol=1e-3, rtol=1e-3) and (rel_l2 <= 5e-4)
    if not ok:
        return False, f"max_abs={(y_op-y_ref).abs().max().item():.4e} rel_l2={rel_l2:.4e}"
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

    for ename, B, N, M, D, gamma, identical in [
        ("edge_1x1",       2,  1,  1,  8, 1.0, False),
        ("edge_rect_small",3,  7, 13, 16, 0.1, False),
        ("edge_identical", 2, 32, 32, 16, 0.5, True),
        ("edge_max_n512",  2, 511, 512, 8, 1.0, False),
    ]:
        torch.manual_seed(950 + N + M)
        x = (torch.randn(B, N, D, device=dev) * 0.5).contiguous()
        y = x.clone() if identical else (torch.randn(B, M, D, device=dev) * 0.5).contiguous()
        y_ref = ref_eager(x, y, gamma)
        y_op = forward(x, y, gamma)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("sdtw_ts_b32_n64_m64_d16",      32,  64,  64, 16, 1.0),
        ("sdtw_audio_b40_n128_m128_d32", 40, 128, 128, 32, 1.0),
        ("sdtw_speech_b40_n256_m256_d32",40, 256, 256, 32, 0.5),
        ("sdtw_rect_b80_n192_m256_d16",  80, 192, 256, 16, 0.25),
        ("sdtw_long_b40_n384_m384_d64",  40, 384, 384, 64, 1.0),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N, M, D, gamma) in enumerate(cases):
        torch.manual_seed(4100 + idx)
        x = (torch.randn(B, N, D, device=dev) * 0.5).contiguous()
        y = (torch.randn(B, M, D, device=dev) * 0.5).contiguous()
        y_ref = ref_eager(x, y, gamma)
        y_op = forward(x, y, gamma)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        t_op = bench_us(lambda: forward(x, y, gamma), warmup=2, iters=8)
        t_eg = bench_us(lambda: ref_eager(x, y, gamma), warmup=1, iters=2)
        roof = roofline_us(B, N, M, D)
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
