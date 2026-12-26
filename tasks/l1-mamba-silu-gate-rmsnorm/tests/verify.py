import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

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
    banned = {"exp", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "sigmoid", "silu", "sqrt"}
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

def ref_eager(x, z, w, group_size, norm_before_gate=True, eps=1e-6):
    M, N = x.shape
    ng = N // group_size
    xf = x.float().view(M, ng, group_size)
    zf = z.float().view(M, ng, group_size)
    wf = w.float().view(1, ng, group_size)
    g = F.silu(zf)
    if norm_before_gate:
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (xf * rstd) * wf * g
    else:
        xg = xf * g
        rstd = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
        y = (xg * rstd) * wf
    return y.view(M, N).to(torch.bfloat16)

def roofline_us(M, N):
    elems = 3 * M * N + N
    return (elems * 2.0 / HBM_PEAK_BPS) * 1e6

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
        from solution import mamba_silu_gate_rmsnorm
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases (M=0, M=1, non-pow2 group 384, large negative z)
    edge_specs = [
        ("edge_m0",        0,  4096, 128, True,  False),
        ("edge_m1_g128",   1,  128,  128, True,  False),
        ("edge_m33_g384",  33, 3072, 384, False, False),
        ("edge_extreme_z", 16, 1024, 256, True,  True),
        ("edge_extreme_0", 16, 1024, 256, False, True),
    ]
    for ename, M, N, G, nbg, ext in edge_specs:
        torch.manual_seed(100 + M + G)
        x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        z = torch.randn(M, N, dtype=torch.bfloat16, device=dev) * (60.0 if ext else 1.0)
        w = torch.randn(N, dtype=torch.bfloat16, device=dev)
        out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device=dev)
        mamba_silu_gate_rmsnorm(x, z, w, out, G, nbg, 1e-6)
        torch.npu.synchronize()
        if M > 0:
            ref = ref_eager(x, z, w, G, nbg, 1e-6)
            if torch.isnan(out).any().item() or torch.isinf(out).any().item():
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": "NaN/Inf"})
                return
            if not torch.allclose(out.float(), ref.float(), atol=3.5e-2, rtol=3.5e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "max_diff": (out.float() - ref.float()).abs().max().item(),
                })
                return

    cases = [
        ("decode_16_N4096_G128_nbg1",     16,   4096, 128,  True),
        ("decode_64_N4096_G128_nbg1",     64,   4096, 128,  True),
        ("prefill_512_N4096_G512_nbg0",   512,  4096, 512,  False),
        ("prefill_2048_N4096_G128_nbg1",  2048, 4096, 128,  True),
        ("prefill_1024_N8192_G8192_nbg0", 1024, 8192, 8192, False),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, N, G, nbg) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        z = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        w = torch.randn(N, dtype=torch.bfloat16, device=dev)
        out = torch.full((M, N), float("nan"), dtype=torch.bfloat16, device=dev)
        mamba_silu_gate_rmsnorm(x, z, w, out, G, nbg, 1e-6)
        torch.npu.synchronize()
        ref = ref_eager(x, z, w, G, nbg, 1e-6)
        if not torch.allclose(out.float(), ref.float(), atol=3.5e-2, rtol=3.5e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (out.float() - ref.float()).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: mamba_silu_gate_rmsnorm(x, z, w, out, G, nbg, 1e-6), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(x, z, w, G, nbg, 1e-6), warmup=6, iters=20)
        roof = roofline_us(M, N)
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
