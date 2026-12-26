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
    banned = {"abs", "add", "bmm", "complex", "conj", "einsum", "matmul", "mm", "mul", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pow", "scaled_dot_product_attention", "square", "sub"}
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

def ref_eager(x_re, x_im, h_re, h_im, window):
    z_re = (x_re * h_re + x_im * h_im) * window
    z_im = (x_im * h_re - x_re * h_im) * window
    power = z_re * z_re + z_im * z_im
    return z_re, z_im, power

def roofline_us(B, N):
    bytes_rw = (5 * B * N + 3 * N) * 4.0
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
        from solution import complex_matched_filter_power
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_b0",           0, 1024),
        ("edge_1x16",         1,   16),
        ("edge_prime_7x1031", 7, 1031),
    ]
    for ename, B, N in edges:
        torch.manual_seed(101 + B + N)
        x_re = torch.randn((B, N), dtype=torch.float32, device=dev)
        x_im = torch.randn((B, N), dtype=torch.float32, device=dev)
        h_re = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        h_im = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        window = torch.hann_window(N, dtype=torch.float32, device=dev)
        o_zr, o_zi, o_pw = complex_matched_filter_power(x_re, x_im, h_re, h_im, window)
        torch.npu.synchronize()
        if any(t.dtype != torch.float32 or tuple(t.shape) != (B, N) for t in (o_zr, o_zi, o_pw)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            return
        if B * N > 0:
            r_zr, r_zi, r_pw = ref_eager(x_re, x_im, h_re, h_im, window)
            if not (
                torch.allclose(o_zr, r_zr, atol=1e-4, rtol=1e-4)
                and torch.allclose(o_zi, r_zi, atol=1e-4, rtol=1e-4)
                and torch.allclose(o_pw, r_pw, atol=1e-4, rtol=1e-4)
            ):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "max_diff": max((o_zr-r_zr).abs().max().item(), (o_zi-r_zi).abs().max().item(), (o_pw-r_pw).abs().max().item()),
                })
                return

    cases = [
        ("radar_b64_n4096",    64,  4096),
        ("radar_b256_n4096",  256,  4096),
        ("sar_b128_n16384",   128, 16384),
        ("sar_b512_n16384",   512, 16384),
        ("radio_b256_n65536", 256, 65536),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, N) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        x_re = torch.randn((B, N), dtype=torch.float32, device=dev)
        x_im = torch.randn((B, N), dtype=torch.float32, device=dev)
        h_re = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        h_im = torch.randn((N,), dtype=torch.float32, device=dev) * 0.5
        window = torch.hann_window(N, dtype=torch.float32, device=dev)

        r_zr, r_zi, r_pw = ref_eager(x_re, x_im, h_re, h_im, window)
        o_zr, o_zi, o_pw = complex_matched_filter_power(x_re, x_im, h_re, h_im, window)
        torch.npu.synchronize()
        if not (
            torch.allclose(o_zr, r_zr, atol=1e-4, rtol=1e-4)
            and torch.allclose(o_zi, r_zi, atol=1e-4, rtol=1e-4)
            and torch.allclose(o_pw, r_pw, atol=1e-4, rtol=1e-4)
        ):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": max((o_zr-r_zr).abs().max().item(), (o_zi-r_zi).abs().max().item(), (o_pw-r_pw).abs().max().item()),
            })
            return
        t_op = bench_us(lambda: complex_matched_filter_power(x_re, x_im, h_re, h_im, window), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(x_re, x_im, h_re, h_im, window), warmup=5, iters=15)
        roof = roofline_us(B, N)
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
