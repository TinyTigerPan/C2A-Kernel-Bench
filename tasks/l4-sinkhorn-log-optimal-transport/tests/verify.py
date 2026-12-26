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
    banned = {"bmm", "cdist", "einsum", "logsumexp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def ref_eager(x, y, log_a, log_b, eps=0.1, n_iters=10):
    B, N, D = x.shape
    M = y.shape[1]
    C = 0.5 * torch.cdist(x, y, p=2.0).pow(2)
    f = torch.zeros((B, N), dtype=torch.float32, device=x.device)
    g = torch.zeros((B, M), dtype=torch.float32, device=x.device)
    for _ in range(n_iters):
        f = -eps * torch.logsumexp((g[:, None, :] - C) / eps + log_b[:, None, :], dim=-1)
        g = -eps * torch.logsumexp((f[:, :, None] - C) / eps + log_a[:, :, None], dim=-2)
    return f.contiguous(), g.contiguous()

def roofline_us(B, N, M, D, n_iters):
    bytes_rw = B * (N * D + M * D + 2 * N + 2 * M) * 4.0
    flops = 2.0 * n_iters * B * N * M * (2.0 * D + 8.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=6):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_pair(fo, go, fr, gr):
    if fo.shape != fr.shape or go.shape != gr.shape or fo.dtype != torch.float32 or go.dtype != torch.float32:
        return False, f"shape/dtype mismatch"
    rf = ((fo - fr).norm() / fr.norm().clamp_min(1e-8)).item()
    rg = ((go - gr).norm() / gr.norm().clamp_min(1e-8)).item()
    ok = torch.allclose(fo, fr, atol=1e-3, rtol=1e-3) and torch.allclose(go, gr, atol=1e-3, rtol=1e-3) and max(rf, rg) <= 5e-4
    if not ok:
        ma = max((fo - fr).abs().max().item(), (go - gr).abs().max().item())
        return False, f"max_abs={ma:.4e} rel_l2={max(rf, rg):.4e}"
    return True, f"rel_l2={max(rf, rg):.2e}"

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

    for ename, B, N, M, D, eps, n_iters in [
        ("edge_rect_small", 1, 17, 23, 16, 0.5,  5),
        ("edge_sharp_eps",  2, 32, 32, 32, 0.05, 8),
        ("edge_single_it",  1, 64, 48, 32, 0.2,  1),
    ]:
        torch.manual_seed(940 + N + M)
        x = (torch.randn(B, N, D, device=dev) * 0.4).contiguous()
        y = (torch.randn(B, M, D, device=dev) * 0.4).contiguous()
        la = torch.log_softmax(torch.randn(B, N, device=dev) * 0.2, dim=-1).contiguous()
        lb = torch.log_softmax(torch.randn(B, M, device=dev) * 0.2, dim=-1).contiguous()
        fr, gr = ref_eager(x, y, la, lb, eps, n_iters)
        fo, go = forward(x, y, la, lb, eps, n_iters)
        torch.npu.synchronize()
        ok, info = check_pair(fo, go, fr, gr)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("ot_pointcloud_n256_m256_d32", 4,  256,  256, 32, 0.1,  10),
        ("ot_bio_n512_m512_d64",        2,  512,  512, 64, 0.1,  10),
        ("ot_vision_n1024_m512_d32",    2, 1024,  512, 32, 0.1,  10),
        ("ot_llm_n1024_m1024_d64",      2, 1024, 1024, 64, 0.1,  10),
        ("ot_large_n2048_m1024_d32",    1, 2048, 1024, 32, 0.08, 20),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N, M, D, eps, n_iters) in enumerate(cases):
        torch.manual_seed(4000 + idx)
        x = (torch.randn(B, N, D, device=dev) * 0.4).contiguous()
        y = (torch.randn(B, M, D, device=dev) * 0.4).contiguous()
        la = torch.log_softmax(torch.randn(B, N, device=dev) * 0.2, dim=-1).contiguous()
        lb = torch.log_softmax(torch.randn(B, M, device=dev) * 0.2, dim=-1).contiguous()
        fr, gr = ref_eager(x, y, la, lb, eps, n_iters)
        fo, go = forward(x, y, la, lb, eps, n_iters)
        torch.npu.synchronize()
        ok, info = check_pair(fo, go, fr, gr)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        iters_op = 5 if N <= 1024 else 3
        iters_eg = 4 if N <= 1024 else 2
        t_op = bench_us(lambda: forward(x, y, la, lb, eps, n_iters), warmup=1, iters=iters_op)
        t_eg = bench_us(lambda: ref_eager(x, y, la, lb, eps, n_iters), warmup=1, iters=iters_eg)
        roof = roofline_us(B, N, M, D, n_iters)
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
