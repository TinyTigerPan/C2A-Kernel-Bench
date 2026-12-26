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
    banned = {"acosh", "arccosh", "bmm", "cdist", "einsum", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def make_poincare_ball(shape, c, seed, dev):
    torch.manual_seed(seed)
    x = torch.randn(shape, device=dev, dtype=torch.float32)
    nrm = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    rad = (torch.rand(shape[:-1] + (1,), device=dev) * 0.75 + 0.05) / math.sqrt(c)
    return (x / nrm * rad).contiguous()

def ref_eager(q, k, v, beta=1.0, c=1.0):
    nq = (q * q).sum(dim=-1, keepdim=True)
    nk = (k * k).sum(dim=-1, keepdim=True)
    sqdist = (nq + nk.transpose(-1, -2) - 2.0 * (q @ k.transpose(-1, -2))).clamp_min(0.0)
    denom = ((1.0 - c * nq) * (1.0 - c * nk.transpose(-1, -2))).clamp_min(1e-6)
    arg = (1.0 + 2.0 * c * sqdist / denom).clamp_min(1.0 + 1e-6)
    d_h = (1.0 / math.sqrt(c)) * torch.log(arg + torch.sqrt(arg * arg - 1.0))
    alpha = (-beta * d_h).softmax(dim=-1)
    nv = (v * v).sum(dim=-1, keepdim=True)
    v_k = (2.0 * v) / (1.0 + c * nv)
    nvk = (v_k * v_k).sum(dim=-1, keepdim=True)
    gamma = torch.rsqrt((1.0 - c * nvk).clamp_min(1e-6))
    w = alpha * gamma.transpose(-1, -2)
    m_k = (w @ v_k) / w.sum(dim=-1, keepdim=True)
    nmk = (m_k * m_k).sum(dim=-1, keepdim=True)
    out = m_k / (1.0 + torch.sqrt((1.0 - c * nmk).clamp_min(1e-6)))
    return out.contiguous()

def roofline_us(B, H, N, D):
    bytes_rw = 4.0 * B * H * N * D * 4.0
    flops = B * H * N * N * (4.0 * D + 24.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_output(y_op, y_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.float32:
        return False, f"shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
    rel_l2 = ((y_op - y_ref).norm() / y_ref.norm().clamp_min(1e-8)).item()
    ok_close = torch.allclose(y_op, y_ref, atol=1e-4, rtol=1e-3)
    if not (ok_close and rel_l2 <= 5e-4):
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

    for ename, B, H, N, D, beta, c, zero_qk in [
        ("edge_small_n16_d32",  1, 2, 16, 32, 1.0, 1.0, False),
        ("edge_nonpow2_n37",    1, 2, 37, 64, 2.5, 0.5, False),
        ("edge_origin_points",  1, 2, 32, 32, 1.0, 2.0, True),
    ]:
        q = make_poincare_ball((B, H, N, D), c, 930 + N, dev)
        k = make_poincare_ball((B, H, N, D), c, 931 + N, dev)
        v = make_poincare_ball((B, H, N, D), c, 932 + N, dev)
        if zero_qk:
            q.zero_(); k.zero_()
        y_ref = ref_eager(q, k, v, beta, c)
        y_op = forward(q, k, v, beta, c)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("hyp_graph_n256_d32", 2, 8,  256, 32, 1.5, 1.0),
        ("hyp_tree_n512_d64",  2, 8,  512, 64, 1.0, 1.0),
        ("hyp_llm_n1024_d64",  2, 8, 1024, 64, 2.0, 0.5),
        ("hyp_llm_n2048_d32",  1, 8, 2048, 32, 1.5, 1.0),
        ("hyp_llm_n2048_d64",  1, 8, 2048, 64, 1.0, 2.0),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, N, D, beta, c) in enumerate(cases):
        q = make_poincare_ball((B, H, N, D), c, 3900 + idx*3, dev)
        k = make_poincare_ball((B, H, N, D), c, 3901 + idx*3, dev)
        v = make_poincare_ball((B, H, N, D), c, 3902 + idx*3, dev)
        y_ref = ref_eager(q, k, v, beta, c)
        y_op = forward(q, k, v, beta, c)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        iters_op = 5 if N <= 1024 else 3
        iters_eg = 4 if N <= 1024 else 2
        t_op = bench_us(lambda: forward(q, k, v, beta, c), warmup=1, iters=iters_op)
        t_eg = bench_us(lambda: ref_eager(q, k, v, beta, c), warmup=1, iters=iters_eg)
        roof = roofline_us(B, H, N, D)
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
