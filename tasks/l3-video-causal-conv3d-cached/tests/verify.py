import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12
VEC_PEAK_FLOPS = 19.6e12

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
    banned = {"bmm", "cat", "conv3d", "einsum", "group_norm", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "pad", "scaled_dot_product_attention", "sigmoid", "silu"}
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

def make_inputs(B, Ci, Co, T, H, W, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = (torch.randn(B, Ci, T, H, W, generator=g) * 0.25).to(dev, torch.bfloat16).contiguous()
    tc = (torch.randn(B, Ci, 2, H, W, generator=g) * 0.25).to(dev, torch.bfloat16).contiguous()
    w = (torch.randn(Co, Ci, 3, 3, 3, generator=g) * (1.0 / math.sqrt(Ci * 27))).to(dev, torch.bfloat16).contiguous()
    b = (torch.randn(Co, generator=g) * 0.05).to(dev, torch.bfloat16).contiguous()
    gw = (torch.randn(Co, generator=g) * 0.1 + 1.0).to(dev, torch.bfloat16).contiguous()
    gb = (torch.randn(Co, generator=g) * 0.05).to(dev, torch.bfloat16).contiguous()
    return x, tc, w, b, gw, gb

def ref_eager(x, tc, w, b, gw, gb, G, eps=1e-6):
    x_cat = torch.cat([tc, x], dim=2)
    y = F.conv3d(x_cat.float(), w.float(), b.float(), stride=1, padding=(0, 1, 1))
    y_gn = F.group_norm(y, G, gw.float(), gb.float(), eps)
    return F.silu(y_gn).to(torch.bfloat16)

def roofline_us(B, Ci, Co, T, H, W):
    bytes_rw = (B * Ci * (T + 2) * H * W + Co * Ci * 27 + Co * 3 + B * Co * T * H * W) * 2.0
    cube_flops = 2.0 * B * T * H * W * Co * Ci * 27.0
    vec_flops = 12.0 * B * T * H * W * Co
    return max(bytes_rw / HBM_PEAK_BPS, cube_flops / CUBE_PEAK_FLOPS, vec_flops / VEC_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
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
        from solution import video_causal_conv3d_cached
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases
    for ename, B, Ci, Co, T, H, W, G in [
        ("edge_t1_small", 1, 32, 32, 1, 4, 4, 8),
        ("edge_nonsquare", 1, 64, 64, 3, 7, 11, 8),
    ]:
        inp = make_inputs(B, Ci, Co, T, H, W, dev, seed=77)
        ref = ref_eager(*inp, G, 1e-6)
        out = video_causal_conv3d_cached(*inp, G, 1e-6)
        torch.npu.synchronize()
        diff = (out.float() - ref.float()).abs()
        if out.shape != ref.shape or out.dtype != torch.bfloat16 or diff.max().item() > 4e-2 or diff.mean().item() > 5e-3:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "max": diff.max().item(), "mean": diff.mean().item(),
            })
            return

    cases = [
        ("wan_vae_b1_c64_t4_16x16",   1,  64,  64, 4, 16, 16,  8),
        ("wan_vae_b1_c128_t4_16x16",  1, 128, 128, 4, 16, 16, 16),
        ("wan_vae_b1_c64_t8_32x32",   1,  64,  64, 8, 32, 32,  8),
        ("cogvideo_b2_c128_t4_24x24", 2, 128, 128, 4, 24, 24, 16),
        ("wan_vae_b1_c128_t8_32x32",  1, 128, 128, 8, 32, 32, 16),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, B, Ci, Co, T, H, W, G in cases:
        inp = make_inputs(B, Ci, Co, T, H, W, dev, seed=42)
        ref = ref_eager(*inp, G, 1e-6)
        out = video_causal_conv3d_cached(*inp, G, 1e-6)
        torch.npu.synchronize()
        diff = (out.float() - ref.float()).abs()
        me, mx = diff.mean().item(), diff.max().item()
        if not (out.shape == ref.shape and out.dtype == torch.bfloat16 and me < 5e-3 and mx < 4e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, "mean": me, "max": mx,
            })
            return
        t_op = bench_us(lambda: video_causal_conv3d_cached(*inp, G, 1e-6), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(*inp, G, 1e-6), warmup=2, iters=6)
        roof = roofline_us(B, Ci, Co, T, H, W)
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
