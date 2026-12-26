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
    banned = {"exp", "index_add", "index_add_", "index_put_", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter_add", "scatter_add_", "sqrt"}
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

def ref_nufft(x, y, z, c_re, c_im, N, beta, w):
    dev = x.device
    inv_2pi = 1.0 / (2.0 * math.pi)
    gx = x * (N * inv_2pi)
    gy = y * (N * inv_2pi)
    gz = z * (N * inv_2pi)
    half = w // 2
    inv_half = 2.0 / float(w)
    i0x = torch.floor(gx).to(torch.int64) - (half - 1)
    i0y = torch.floor(gy).to(torch.int64) - (half - 1)
    i0z = torch.floor(gz).to(torch.int64) - (half - 1)
    ks = torch.arange(w, device=dev, dtype=torch.int64)
    def phi_1d(i0, g):
        idx = i0.unsqueeze(1) + ks.unsqueeze(0)
        s = idx.float() - g.unsqueeze(1)
        arg = (1.0 - (s * inv_half) ** 2).clamp(min=0.0)
        return torch.exp(beta * (torch.sqrt(arg) - 1.0)), torch.remainder(idx, N)
    px, ix = phi_1d(i0x, gx)
    py, iy = phi_1d(i0y, gy)
    pz, iz = phi_1d(i0z, gz)
    grid_re = torch.zeros(N * N * N, dtype=torch.float32, device=dev)
    grid_im = torch.zeros(N * N * N, dtype=torch.float32, device=dev)
    M = x.shape[0]
    chunk = 16384
    for s in range(0, M, chunk):
        e = min(M, s + chunk)
        w3 = (pz[s:e, :, None, None] * py[s:e, None, :, None] * px[s:e, None, None, :]).reshape(-1)
        idx3 = (iz[s:e, :, None, None] * (N * N) + iy[s:e, None, :, None] * N + ix[s:e, None, None, :]).reshape(-1)
        cre = c_re[s:e].repeat_interleave(w * w * w)
        cim = c_im[s:e].repeat_interleave(w * w * w)
        grid_re.scatter_add_(0, idx3, cre * w3)
        grid_im.scatter_add_(0, idx3, cim * w3)
    return grid_re.view(N, N, N), grid_im.view(N, N, N)

def roofline_us(M, N, w):
    bytes_rw = (M * 5 + N * N * N * 2) * 4
    flops = M * (3.0 * w * 10.0 + 4.0 * w * w * w)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_match(g_re, g_im, r_re, r_im):
    if g_re.shape != r_re.shape or g_im.shape != r_im.shape:
        return False, f"shape mismatch {g_re.shape}"
    if not (torch.isfinite(g_re).all() and torch.isfinite(g_im).all()):
        return False, "non-finite output"
    err = max((g_re - r_re).abs().max().item(), (g_im - r_im).abs().max().item())
    scale = max(r_re.abs().max().item(), r_im.abs().max().item(), 1.0)
    if err > 5e-4 * scale:
        return False, f"max_err={err:.3e} (scale={scale:.2f})"
    return True, f"max_err={err:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import cufinufft_es_spread_3d
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: boundary wrap near 0 and 2*pi, non-multiple-of-chunk M=777, N=16
    torch.manual_seed(666)
    M_e = 777
    x_e = torch.rand(M_e, dtype=torch.float32, device=dev) * (2.0 * math.pi)
    y_e = torch.rand(M_e, dtype=torch.float32, device=dev) * (2.0 * math.pi)
    z_e = torch.rand(M_e, dtype=torch.float32, device=dev) * (2.0 * math.pi)
    x_e[:5] = 0.0; y_e[:5] = 2.0 * math.pi - 1e-4; z_e[:5] = 1e-5
    cre_e = torch.randn(M_e, dtype=torch.float32, device=dev)
    cim_e = torch.randn(M_e, dtype=torch.float32, device=dev)
    r_re_e, r_im_e = ref_nufft(x_e, y_e, z_e, cre_e, cim_e, 16, 13.8, 6)
    g_re_e, g_im_e = cufinufft_es_spread_3d(x_e, y_e, z_e, cre_e, cim_e, 16, 13.8, 6)
    torch.npu.synchronize()
    ok_e, msg_e = check_match(g_re_e, g_im_e, r_re_e, r_im_e)
    if not ok_e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": msg_e})
        return

    cases = [
        ("nufft_m16384_n32_w6",   16384, 32, 13.8, 6),
        ("nufft_m65536_n32_w6",   65536, 32, 13.8, 6),
        ("nufft_m65536_n64_w6",   65536, 64, 13.8, 6),
        ("nufft_m131072_n64_w6", 131072, 64, 13.8, 6),
        ("nufft_m32768_n48_w6",   32768, 48, 13.8, 6),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for i, (name, M, N, beta, w_val) in enumerate(cases):
        torch.manual_seed(4500 + i)
        x = torch.rand(M, dtype=torch.float32, device=dev) * (2.0 * math.pi)
        y = torch.rand(M, dtype=torch.float32, device=dev) * (2.0 * math.pi)
        z = torch.rand(M, dtype=torch.float32, device=dev) * (2.0 * math.pi)
        c_re = torch.randn(M, dtype=torch.float32, device=dev)
        c_im = torch.randn(M, dtype=torch.float32, device=dev)

        r_re, r_im = ref_nufft(x, y, z, c_re, c_im, N, beta, w_val)
        g_re, g_im = cufinufft_es_spread_3d(x, y, z, c_re, c_im, N, beta, w_val)
        torch.npu.synchronize()
        ok, info = check_match(g_re, g_im, r_re, r_im)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": info})
            return

        t_op = bench_us(lambda: cufinufft_es_spread_3d(x, y, z, c_re, c_im, N, beta, w_val), 3, 10)
        t_eg = bench_us(lambda: ref_nufft(x, y, z, c_re, c_im, N, beta, w_val), 2, 5)
        roof = roofline_us(M, N, w_val)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "quality": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
