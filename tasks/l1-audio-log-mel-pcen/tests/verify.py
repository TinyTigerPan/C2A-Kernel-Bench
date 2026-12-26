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
    banned = {"add", "div", "exp", "expm1", "log", "log1p", "mul", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pow", "rsqrt", "scaled_dot_product_attention", "sqrt", "sub"}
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

def ref_eager(energy, smooth_m, alpha, delta, root_r, eps=1e-6):
    a = alpha.view(1, 1, -1)
    d = delta.view(1, 1, -1)
    r = root_r.view(1, 1, -1)
    gain = torch.exp(-a * torch.log(eps + smooth_m))
    base = energy * gain + d
    return torch.exp(r * torch.log(base)) - torch.exp(r * torch.log(d))

def roofline_us(B, T, F):
    bytes_rw = (3 * B * T * F + 3 * F) * 4.0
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
        from solution import audio_log_mel_pcen
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_b0",      0, 16, 80),
        ("edge_1x1x16",  1,  1, 16),
        ("edge_3x17x64", 3, 17, 64),
    ]
    for ename, B, T, F in edges:
        torch.manual_seed(101 + B + T + F)
        energy = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        smooth_m = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        alpha = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.5, 0.98)
        delta = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(1.0, 3.0)
        root_r = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.25, 0.75)
        op = audio_log_mel_pcen(energy, smooth_m, alpha, delta, root_r, 1e-6)
        torch.npu.synchronize()
        if op.dtype != torch.float32 or tuple(op.shape) != (B, T, F):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            return
        if B * T * F > 0:
            ref = ref_eager(energy, smooth_m, alpha, delta, root_r, 1e-6)
            if not torch.allclose(op, ref, atol=5e-4, rtol=5e-4):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "max_diff": (op - ref).abs().max().item(),
                })
                return

    cases = [
        ("asr_b4_t256_f80",     4,  256,  80),
        ("asr_b16_t512_f80",   16,  512,  80),
        ("asr_b32_t1024_f128", 32, 1024, 128),
        ("asr_b64_t512_f128",  64,  512, 128),
        ("asr_b16_t2048_f128", 16, 2048, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, T, F) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        energy = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        smooth_m = torch.rand((B, T, F), dtype=torch.float32, device=dev) * 10.0
        alpha = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.5, 0.98)
        delta = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(1.0, 3.0)
        root_r = torch.empty((F,), dtype=torch.float32, device=dev).uniform_(0.25, 0.75)

        ref = ref_eager(energy, smooth_m, alpha, delta, root_r, 1e-6)
        op = audio_log_mel_pcen(energy, smooth_m, alpha, delta, root_r, 1e-6)
        torch.npu.synchronize()
        if op.dtype != torch.float32 or tuple(op.shape) != (B, T, F) or not torch.allclose(op, ref, atol=5e-4, rtol=5e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (op - ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: audio_log_mel_pcen(energy, smooth_m, alpha, delta, root_r, 1e-6), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(energy, smooth_m, alpha, delta, root_r, 1e-6), warmup=5, iters=15)
        roof = roofline_us(B, T, F)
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
