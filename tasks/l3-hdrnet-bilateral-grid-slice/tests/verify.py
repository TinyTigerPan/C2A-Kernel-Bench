import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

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
    banned = {"bmm", "einsum", "grid_sample", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention"}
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

def make_hdrnet_inputs(B, H, W, D_g, H_g, W_g, seed, dev):
    torch.manual_seed(seed)
    grid = (torch.randn((B, 12, D_g, H_g, W_g), dtype=torch.float32, device=dev) * 0.5).contiguous()
    guide = torch.rand((B, H, W), dtype=torch.float32, device=dev).contiguous()
    img = torch.rand((B, 3, H, W), dtype=torch.float32, device=dev).contiguous()
    return grid, guide, img

def ref_hdrnet(grid, guide, img):
    B, _, H, W = img.shape
    dev = img.device
    ux = (2.0 * (torch.arange(W, device=dev, dtype=torch.float32) + 0.5) / W - 1.0).view(1, 1, 1, W).expand(B, 1, H, W)
    uy = (2.0 * (torch.arange(H, device=dev, dtype=torch.float32) + 0.5) / H - 1.0).view(1, 1, H, 1).expand(B, 1, H, W)
    uz = (2.0 * guide.clamp(0.0, 1.0) - 1.0).unsqueeze(1)
    coords = torch.stack([ux, uy, uz], dim=-1)
    sliced = F.grid_sample(grid, coords, mode="bilinear", padding_mode="border", align_corners=False).squeeze(2)
    A = sliced.view(B, 3, 4, H, W)
    return (A[:, :, :3] * img.unsqueeze(1)).sum(dim=2) + A[:, :, 3]

def roofline_us(B, H, W, D_g, H_g, W_g):
    bytes_rw = (B * 12 * D_g * H_g * W_g + B * H * W * (1 + 3 + 3)) * 4
    flops = B * H * W * (12 * 15 + 18)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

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
        from solution import hdrnet_bilateral_grid_slice
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: out-of-range guide values (<0 and >1 clamped), odd H/W, tiny 1x1x1 grid
    try:
        grid_e = torch.randn((2, 12, 4, 5, 7), dtype=torch.float32, device=dev) * 0.5
        guide_e = torch.rand((2, 31, 43), dtype=torch.float32, device=dev) * 1.4 - 0.2
        img_e = torch.rand((2, 3, 31, 43), dtype=torch.float32, device=dev)
        ref_e = ref_hdrnet(grid_e, guide_e, img_e)
        got_e = hdrnet_bilateral_grid_slice(grid_e, guide_e, img_e)
        torch.npu.synchronize()
        if (got_e - ref_e).abs().max().item() > 1e-3:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "clamped_guide_odd_dims"})
            return
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "edge_error": str(e)})
        return

    cases = [
        ("hdr_b1_512x512_g8x16x16",    1, 512,  512,  8,  16, 16),
        ("hdr_b2_720x1280_g8x16x16",   2, 720,  1280, 8,  16, 16),
        ("hdr_b1_1080x1920_g16x16x16", 1, 1080, 1920, 16, 16, 16),
        ("hdr_b4_512x512_g16x16x16",   4, 512,  512,  16, 16, 16),
        ("hdr_b1_1080x1920_g8x32x32",  1, 1080, 1920, 8,  32, 32),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, B, H, W, Dg, Hg, Wg in cases:
        inp = make_hdrnet_inputs(B, H, W, Dg, Hg, Wg, 300 + H + Dg, dev)
        ref = ref_hdrnet(*inp)
        got = hdrnet_bilateral_grid_slice(*inp)
        torch.npu.synchronize()
        max_err = (got - ref).abs().max().item()
        mean_err = (got - ref).abs().mean().item()
        if max_err > 1e-3 or math.isnan(max_err):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "max_err": max_err})
            return
        t_op = bench_us(lambda: hdrnet_bilateral_grid_slice(*inp), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_hdrnet(*inp), warmup=2, iters=8)
        roof = roofline_us(B, H, W, Dg, Hg, Wg)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "max_err": round(max_err, 7), "mean_err": round(mean_err, 8),
            "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
