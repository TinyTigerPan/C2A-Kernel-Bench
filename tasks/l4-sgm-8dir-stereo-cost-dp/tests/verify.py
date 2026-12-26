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
    banned = {"clamp", "min", "minimum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

def ref_sgm(cost_vol, p1, p2):
    H, W, D = cost_vol.shape
    inf = 1e30

    def step_dp(c_cur, prev):
        m = prev.min(dim=-1, keepdim=True).values
        left = torch.empty_like(prev)
        left[..., 0] = inf
        left[..., 1:] = prev[..., :-1] + p1
        right = torch.empty_like(prev)
        right[..., -1] = inf
        right[..., :-1] = prev[..., 1:] + p1
        best = torch.minimum(torch.minimum(prev, left), torch.minimum(right, m + p2))
        return c_cur + best - m

    agg = torch.zeros_like(cost_vol)

    prev = cost_vol[:, 0, :]
    agg[:, 0, :] += prev
    for x in range(1, W):
        prev = step_dp(cost_vol[:, x, :], prev)
        agg[:, x, :] += prev

    prev = cost_vol[:, W - 1, :]
    agg[:, W - 1, :] += prev
    for x in range(W - 2, -1, -1):
        prev = step_dp(cost_vol[:, x, :], prev)
        agg[:, x, :] += prev

    prev = cost_vol[0, :, :]
    agg[0, :, :] += prev
    for y in range(1, H):
        prev = step_dp(cost_vol[y, :, :], prev)
        agg[y, :, :] += prev

    prev = cost_vol[H - 1, :, :]
    agg[H - 1, :, :] += prev
    for y in range(H - 2, -1, -1):
        prev = step_dp(cost_vol[y, :, :], prev)
        agg[y, :, :] += prev

    prev = cost_vol[0, :, :]
    agg[0, :, :] += prev
    for y in range(1, H):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[1:, :] = step_dp(cost_vol[y, 1:, :], prev[:-1, :])
        agg[y, :, :] += cur
        prev = cur

    prev = cost_vol[H - 1, :, :]
    agg[H - 1, :, :] += prev
    for y in range(H - 2, -1, -1):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[:-1, :] = step_dp(cost_vol[y, :-1, :], prev[1:, :])
        agg[y, :, :] += cur
        prev = cur

    prev = cost_vol[0, :, :]
    agg[0, :, :] += prev
    for y in range(1, H):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[:-1, :] = step_dp(cost_vol[y, :-1, :], prev[1:, :])
        agg[y, :, :] += cur
        prev = cur

    prev = cost_vol[H - 1, :, :]
    agg[H - 1, :, :] += prev
    for y in range(H - 2, -1, -1):
        cur = cost_vol[y, :, :].clone()
        if W > 1:
            cur[1:, :] = step_dp(cost_vol[y, 1:, :], prev[:-1, :])
        agg[y, :, :] += cur
        prev = cur

    return agg

def roofline_us(H, W, D):
    # Minimum theoretical HBM traffic: read cost_vol once + write agg_cost once (or 8-dir fused), compute = 8 * H * W * D * 9 ops
    bytes_rw = 2 * H * W * D * 4
    flops = 8.0 * H * W * D * 9.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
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
        from solution import sgm_8dir_stereo_cost_dp
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: non-square tiny images (1x1, 7x11, p1=0, p2=0)
    try:
        for (eh, ew, ed, ep1, ep2) in [(1, 1, 64, 10.0, 120.0), (7, 11, 64, 0.0, 0.0), (9, 5, 128, 8.0, 80.0)]:
            torch.manual_seed(77 + eh * 13 + ew)
            cv_e = (torch.rand((eh, ew, ed), dtype=torch.float32, device=dev) * 50.0).contiguous()
            ref_e = ref_sgm(cv_e, ep1, ep2)
            got_e = sgm_8dir_stereo_cost_dp(cv_e, ep1, ep2)
            torch.npu.synchronize()
            if (got_e - ref_e).abs().max().item() > 1e-3:
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"{eh}x{ew}x{ed}"})
                return
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "edge_error": str(e)})
        return

    cases = [
        ("stereo_128x160_d64",  128, 160, 64,  10.0, 120.0),
        ("stereo_240x320_d64",  240, 320, 64,  10.0, 120.0),
        ("stereo_256x512_d64",  256, 512, 64,  10.0, 120.0),
        ("stereo_180x320_d128", 180, 320, 128, 12.0, 150.0),
        ("stereo_360x640_d64",  360, 640, 64,  10.0, 120.0),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, H, W, D, p1, p2 in cases:
        torch.manual_seed(400 + H + D)
        cv = (torch.rand((H, W, D), dtype=torch.float32, device=dev) * 64.0).contiguous()
        ref = ref_sgm(cv, p1, p2)
        got = sgm_8dir_stereo_cost_dp(cv, p1, p2)
        torch.npu.synchronize()
        max_err = (got - ref).abs().max().item()
        mean_err = (got - ref).abs().mean().item()
        if max_err > 1e-3 or math.isnan(max_err):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "max_err": max_err})
            return
        t_op = bench_us(lambda: sgm_8dir_stereo_cost_dp(cv, p1, p2), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_sgm(cv, p1, p2), warmup=1, iters=3)
        roof = roofline_us(H, W, D)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "max_err": round(max_err, 7), "mean_err": round(mean_err, 8),
            "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
