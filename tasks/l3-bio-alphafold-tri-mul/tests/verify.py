import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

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
    banned = {"bmm", "einsum", "layer_norm", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_layer_norm", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sigmoid"}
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

def ref_eager(a_proj, a_gate, b_proj, b_gate, out_gate, ln_w, ln_b, eps=1e-5):
    a = a_proj.float() * torch.sigmoid(a_gate.float())
    b = b_proj.float() * torch.sigmoid(b_gate.float())
    t = torch.einsum("bikc,bjkc->bijc", a, b)
    t_norm = F.layer_norm(t, (t.size(-1),), ln_w.float(), ln_b.float(), eps)
    out = t_norm * torch.sigmoid(out_gate.float())
    return out.to(torch.bfloat16)

def roofline_us(B, N, C):
    bytes_rw = 6 * B * N * N * C * 2.0 + 2 * C * 4.0
    flops = 2.0 * B * N * N * N * C
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=12):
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
        from solution import triangle_mul_outgoing
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, N, C in [
        ("edge_n1_c64", 1, 1, 64),
        ("edge_n17_c64", 1, 17, 64),
        ("edge_b2_n33_c128", 2, 33, 128),
    ]:
        torch.manual_seed(101 + N + C)
        a_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        a_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        b_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        b_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        o_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        lw = torch.randn(C, dtype=torch.float32, device=dev) * 0.5 + 1.0
        lb = torch.randn(C, dtype=torch.float32, device=dev) * 0.1
        y_ref = ref_eager(a_p, a_g, b_p, b_g, o_g, lw, lb)
        y_op = triangle_mul_outgoing(a_p, a_g, b_p, b_g, o_g, lw, lb)
        torch.npu.synchronize()
        if not torch.allclose(y_op.float(), y_ref.float(), atol=3.5e-2, rtol=3.5e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "diff": (y_op.float() - y_ref.float()).abs().max().item(),
            })
            return

    cases = [
        ("tri_mul_b1_n128_c64",  1, 128,  64),
        ("tri_mul_b2_n128_c128", 2, 128, 128),
        ("tri_mul_b1_n256_c128", 1, 256, 128),
        ("tri_mul_b2_n192_c128", 2, 192, 128),
        ("tri_mul_b1_n384_c128", 1, 384, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N, C) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        a_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        a_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        b_p = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev) * 0.2
        b_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        o_g = torch.randn(B, N, N, C, dtype=torch.bfloat16, device=dev)
        lw = torch.randn(C, dtype=torch.float32, device=dev) * 0.5 + 1.0
        lb = torch.randn(C, dtype=torch.float32, device=dev) * 0.1
        y_ref = ref_eager(a_p, a_g, b_p, b_g, o_g, lw, lb)
        y_op = triangle_mul_outgoing(a_p, a_g, b_p, b_g, o_g, lw, lb)
        torch.npu.synchronize()
        if not torch.allclose(y_op.float(), y_ref.float(), atol=3.5e-2, rtol=3.5e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "diff": (y_op.float() - y_ref.float()).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: triangle_mul_outgoing(a_p, a_g, b_p, b_g, o_g, lw, lb))
        t_eg = bench_us(lambda: ref_eager(a_p, a_g, b_p, b_g, o_g, lw, lb), warmup=3, iters=8)
        roof = roofline_us(B, N, C)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(hr)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(hr, 3),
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
