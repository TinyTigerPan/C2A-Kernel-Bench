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
    banned = {"addmm", "bmm", "einsum", "fft", "hadamard", "irfft", "kron", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rfft", "scaled_dot_product_attention"}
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

def ref_eager(x, scale=None):
    M, N = x.shape
    if scale is None:
        scale = 1.0 / math.sqrt(N)
    if M == 0:
        return torch.empty_like(x)
    y = x.float()
    h = 1
    while h < N:
        y = y.view(M, N // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(M, N)
        h *= 2
    return (y * scale).to(torch.bfloat16)

def roofline_us(M, N):
    return (2.0 * M * N * 2.0 / HBM_PEAK_BPS) * 1e6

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
        from solution import fast_walsh_hadamard_transform
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edge_specs = [
        ("edge_m0_n256",       0,  256,  None),
        ("edge_m1_n256",       1,  256,  None),
        ("edge_m7_n512_sc",    7,  512,  0.25),
        ("edge_m33_n4096",    33, 4096,  None),
    ]
    for ename, M, N, sc in edge_specs:
        torch.manual_seed(101 + M + N)
        x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        y_op = fast_walsh_hadamard_transform(x, sc)
        torch.npu.synchronize()
        if y_op.shape != (M, N) or y_op.dtype != torch.bfloat16:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                         {"anti_cheat_msg": ac_msg, "failed_edge": ename, "bad_shape_or_dtype": str((y_op.shape, y_op.dtype))})
            return
        if M > 0:
            y_ref = ref_eager(x, sc)
            if not torch.allclose(y_op.float(), y_ref.float(), atol=3e-2, rtol=3e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                             {"anti_cheat_msg": ac_msg, "failed_edge": ename,
                              "max_diff": (y_op.float() - y_ref.float()).abs().max().item()})
                return

    cases = [
        ("decode_m64_n1024",    64,   1024),
        ("prefill_m1024_n2048", 1024, 2048),
        ("prefill_m4096_n4096", 4096, 4096),
        ("prefill_m2048_n512",  2048, 512),
        ("prefill_m8192_n4096", 8192, 4096),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, N) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        x = torch.randn(M, N, dtype=torch.bfloat16, device=dev)
        y_ref = ref_eager(x)
        y_op = fast_walsh_hadamard_transform(x)
        torch.npu.synchronize()
        if not torch.allclose(y_op.float(), y_ref.float(), atol=3e-2, rtol=3e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (y_op.float() - y_ref.float()).abs().max().item(),
            })
            return

        t_op = bench_us(lambda: fast_walsh_hadamard_transform(x), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(x), warmup=5, iters=15)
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
