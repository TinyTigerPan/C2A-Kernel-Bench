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
    banned = {"add", "cat", "clamp", "clip", "concat", "div", "grid_sample", "interpolate", "mul", "normalize", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "repeat_interleave", "scaled_dot_product_attention", "stack", "sub"}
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

def ref_eager(y_plane, uv_plane, mean, inv_std):
    B, H, W = y_plane.shape
    y = y_plane.float() / 255.0
    uv = uv_plane.view(B, H // 2, W // 2, 2).float() / 255.0 - 0.5
    uv = uv.unsqueeze(2).unsqueeze(4).expand(B, H // 2, 2, W // 2, 2, 2).reshape(B, H, W, 2)
    u = uv[..., 0]
    v = uv[..., 1]
    r = (y + 1.5748 * v).clamp(0.0, 1.0)
    g = (y - 0.1873 * u - 0.4681 * v).clamp(0.0, 1.0)
    b = (y + 1.8556 * u).clamp(0.0, 1.0)
    rgb = torch.stack([r, g, b], dim=1)
    out = (rgb - mean.view(1, 3, 1, 1)) * inv_std.view(1, 3, 1, 1)
    return out.to(torch.float16)

def roofline_us(B, H, W):
    bytes_rw = 7.5 * B * H * W + 24.0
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
        from solution import nv12_to_rgb_norm
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32, device=dev)
    inv_std = torch.tensor([1.0/0.229, 1.0/0.224, 1.0/0.225], dtype=torch.float32, device=dev)

    edges = [
        ("edge_b0",        0, 16, 16),
        ("edge_2x2",       1,  2,  2),
        ("edge_odd_align", 2, 18, 34),
    ]
    for ename, B, H, W in edges:
        torch.manual_seed(101 + B + H + W)
        y = torch.randint(0, 256, (B, H, W), dtype=torch.uint8, device=dev)
        uv = torch.randint(0, 256, (B, H // 2, W), dtype=torch.uint8, device=dev)
        op = nv12_to_rgb_norm(y, uv, mean, inv_std)
        torch.npu.synchronize()
        if op.dtype != torch.float16 or tuple(op.shape) != (B, 3, H, W):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "shape": list(op.shape), "dtype": str(op.dtype)})
            return
        if B * H * W > 0:
            ref = ref_eager(y, uv, mean, inv_std)
            if not torch.allclose(op.float(), ref.float(), atol=1e-2, rtol=1e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "max_diff": (op.float() - ref.float()).abs().max().item(),
                })
                return

    cases = [
        ("hd720_b1",   1,  720, 1280),
        ("hd720_b4",   4,  720, 1280),
        ("fhd1080_b1", 1, 1080, 1920),
        ("fhd1080_b4", 4, 1080, 1920),
        ("vlm512_b8",  8,  512,  512),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, W) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        y = torch.randint(0, 256, (B, H, W), dtype=torch.uint8, device=dev)
        uv = torch.randint(0, 256, (B, H // 2, W), dtype=torch.uint8, device=dev)
        ref = ref_eager(y, uv, mean, inv_std)
        op = nv12_to_rgb_norm(y, uv, mean, inv_std)
        torch.npu.synchronize()
        if op.dtype != torch.float16 or tuple(op.shape) != (B, 3, H, W) or not torch.allclose(op.float(), ref.float(), atol=1e-2, rtol=1e-2):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (op.float() - ref.float()).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: nv12_to_rgb_norm(y, uv, mean, inv_std), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(y, uv, mean, inv_std), warmup=5, iters=15)
        roof = roofline_us(B, H, W)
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
