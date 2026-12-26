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

def ref_eager(x, w_packed, w_scale):
    N, K5 = w_packed.shape
    w = w_packed.to(torch.int32)
    t0 = (w % 3) - 1; w = w // 3
    t1 = (w % 3) - 1; w = w // 3
    t2 = (w % 3) - 1; w = w // 3
    t3 = (w % 3) - 1; w = w // 3
    t4 = (w % 3) - 1
    wt = torch.stack([t0, t1, t2, t3, t4], dim=-1).reshape(N, K5 * 5).to(torch.float32)
    y = (x.float() @ wt.t()) * w_scale[None, :]
    return y.to(torch.bfloat16).contiguous()

def roofline_us(M, N, K):
    bytes_rw = M * K * 2.0 + N * (K // 5) * 1.0 + N * 4.0 + M * N * 2.0
    flops = 2.0 * M * N * K
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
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
    denom = b.norm().item()
    rel_l2 = (a - b).norm().item() / max(denom, 1e-8) if denom > 1e-6 else (a - b).abs().max().item()
    ok_close = torch.allclose(a, b, atol=0.05, rtol=0.015)
    if not (ok_close and rel_l2 <= 0.005):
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

    # Edge cases: all 243 byte codes, all-zero trits (121), extreme +1/-1 (242/0)
    torch.manual_seed(920)
    x_e1 = (torch.randn(1, 160, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    wp_e1 = (torch.arange(32 * 32, device=dev) % 243).reshape(32, 32).to(torch.uint8).contiguous()
    ws_e1 = (torch.rand(32, device=dev) * 0.2 + 0.1).to(torch.float32).contiguous()

    x_e2 = (torch.randn(4, 320, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    wp_e2 = torch.full((64, 64), 121, dtype=torch.uint8, device=dev).contiguous()
    ws_e2 = torch.ones(64, dtype=torch.float32, device=dev).contiguous()

    x_e3 = (torch.randn(3, 160, device=dev) * 0.5).to(torch.bfloat16).contiguous()
    wp_e3 = torch.where((torch.arange(48, device=dev)[:, None] % 2) == 0,
                        torch.full((48, 32), 242, dtype=torch.uint8, device=dev),
                        torch.zeros((48, 32), dtype=torch.uint8, device=dev)).contiguous()
    ws_e3 = (torch.rand(48, device=dev) * 0.1 + 0.05).to(torch.float32).contiguous()

    for ename, (xe, wpe, wse) in [
        ("edge_all_243_codes", (x_e1, wp_e1, ws_e1)),
        ("edge_all_zero_trits", (x_e2, wp_e2, ws_e2)),
        ("edge_extreme_pos_neg", (x_e3, wp_e3, ws_e3)),
    ]:
        y_ref = ref_eager(xe, wpe, wse)
        y_op = forward(xe, wpe, wse)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("bitnet_decode_m1_n2560_k2560",   1, 2560, 2560),
        ("bitnet_decode_m1_n6912_k2560",   1, 6912, 2560),
        ("bitnet_batch_m8_n2560_k6880",    8, 2560, 6880),
        ("bitnet_batch_m16_n4096_k4000",  16, 4096, 4000),
        ("bitnet_prefill_m32_n2560_k6880",32, 2560, 6880),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, N, K) in enumerate(cases):
        torch.manual_seed(3800 + idx)
        x = (torch.randn(M, K, device=dev) * 0.25).to(torch.bfloat16).contiguous()
        wp = torch.randint(0, 243, (N, K // 5), dtype=torch.uint8, device=dev).contiguous()
        ws = (torch.rand(N, device=dev) * 0.1 + 0.02).to(torch.float32).contiguous()
        y_ref = ref_eager(x, wp, ws)
        y_op = forward(x, wp, ws)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        t_op = bench_us(lambda: forward(x, wp, ws), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(x, wp, ws), warmup=2, iters=6)
        roof = roofline_us(M, N, K)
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
