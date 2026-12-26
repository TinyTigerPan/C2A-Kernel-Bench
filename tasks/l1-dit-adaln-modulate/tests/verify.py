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
    banned = {"layer_norm", "mean", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_layer_norm", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "std", "var"}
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

def ref_eager(x, residual, gate_msa, scale, shift, eps=1e-6):
    res_f = residual.float() + gate_msa.float().unsqueeze(1) * x.float()
    mean = res_f.mean(dim=-1, keepdim=True)
    var = (res_f - mean).pow(2).mean(dim=-1, keepdim=True)
    x_hat = (res_f - mean) * torch.rsqrt(var + eps)
    mod = x_hat * (1.0 + scale.float().unsqueeze(1)) + shift.float().unsqueeze(1)
    return mod.to(torch.bfloat16), res_f.to(torch.bfloat16)

def roofline_us(B, S, D):
    bytes_rw = (4 * B * S * D + 3 * B * D) * 2.0
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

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
        from solution import dit_adaln_modulate
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_b0",      0, 16,  128),
        ("edge_b1_s1",   1,  1,   64),
        ("edge_b2_s7",   2,  7,  128),
        ("edge_b1_s33",  1, 33, 3072),
    ]
    for ename, B, S, D in edges:
        torch.manual_seed(101 + B + S)
        x = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        r = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        g = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sc = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sh = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        m_op, r_op = dit_adaln_modulate(x, r, g, sc, sh)
        torch.npu.synchronize()
        if B * S > 0:
            m_ref, r_ref = ref_eager(x, r, g, sc, sh)
            if not (torch.allclose(m_op.float(), m_ref.float(), atol=2.5e-2, rtol=2.5e-2) and
                    torch.allclose(r_op.float(), r_ref.float(), atol=2.5e-2, rtol=2.5e-2)):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
                return

    cases = [
        ("flux_b1_s4096_d3072",   1,  4096, 3072),
        ("wan21_b1_s16384_d3072", 1, 16384, 3072),
        ("dit_xl_b4_s2048_d4096", 4,  2048, 4096),
        ("sd35_b2_s4096_d2432",   2,  4096, 2432),
        ("wan21_b2_s8192_d5120",  2,  8192, 5120),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, S, D) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        x = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        r = torch.randn(B, S, D, dtype=torch.bfloat16, device=dev) * 0.5
        g = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sc = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        sh = torch.randn(B, D, dtype=torch.bfloat16, device=dev) * 0.2
        m_ref, r_ref = ref_eager(x, r, g, sc, sh)
        m_op, r_op = dit_adaln_modulate(x, r, g, sc, sh)
        torch.npu.synchronize()
        if not (torch.allclose(m_op.float(), m_ref.float(), atol=2.5e-2, rtol=2.5e-2) and
                torch.allclose(r_op.float(), r_ref.float(), atol=2.5e-2, rtol=2.5e-2)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "dm": (m_op.float() - m_ref.float()).abs().max().item(),
                "dr": (r_op.float() - r_ref.float()).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: dit_adaln_modulate(x, r, g, sc, sh), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(x, r, g, sc, sh), warmup=5, iters=15)
        roof = roofline_us(B, S, D)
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
