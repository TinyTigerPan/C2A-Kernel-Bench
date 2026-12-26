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
    banned = {"exp", "floor", "index_add", "index_add_", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter_add", "scatter_add_"}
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

def make_softsplat_inputs(B, C, H, W, seed, dev):
    torch.manual_seed(seed)
    img = torch.rand((B, C, H, W), dtype=torch.float32, device=dev)
    yy = torch.linspace(-1.0, 1.0, H, device=dev).view(1, 1, H, 1)
    xx = torch.linspace(-1.0, 1.0, W, device=dev).view(1, 1, 1, W)
    dx = 8.0 * torch.sin(3.14 * yy) + 4.0 * torch.cos(2.5 * xx) + 1.5 * torch.randn((B, 1, H, W), device=dev)
    dy = 6.0 * torch.cos(2.8 * xx) - 4.0 * torch.sin(2.2 * yy) + 1.5 * torch.randn((B, 1, H, W), device=dev)
    flow = torch.cat([dx, dy], dim=1).contiguous()
    metric = (torch.randn((B, 1, H, W), dtype=torch.float32, device=dev) * 4.0).contiguous()
    return img, flow, metric

def ref_softsplat(img, flow, metric):
    B, C, H, W = img.shape
    dev = img.device
    HW = H * W
    ez = torch.exp(metric.clamp(-20.0, 20.0))
    gy = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H, 1)
    gx = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, 1, W)
    fx = gx + flow[:, 0:1]
    fy = gy + flow[:, 1:2]
    x0 = fx.floor().to(torch.int64)
    y0 = fy.floor().to(torch.int64)
    wx1 = fx - x0.float()
    wx0 = 1.0 - wx1
    wy1 = fy - y0.float()
    wy0 = 1.0 - wy1

    num = torch.zeros((B, C, HW), dtype=torch.float32, device=dev)
    den = torch.zeros((B, 1, HW), dtype=torch.float32, device=dev)
    img_flat = img.reshape(B, C, HW)
    ez_flat = ez.reshape(B, 1, HW)

    for ox, wx in ((0, wx0), (1, wx1)):
        for oy, wy in ((0, wy0), (1, wy1)):
            tx = x0 + ox
            ty = y0 + oy
            valid = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
            w = (wx * wy * valid.float()).reshape(B, 1, HW) * ez_flat
            idx = (ty.clamp(0, H - 1) * W + tx.clamp(0, W - 1)).reshape(B, 1, HW)
            den.scatter_add_(2, idx, w)
            num.scatter_add_(2, idx.expand(B, C, HW), img_flat * w)

    den = den.reshape(B, 1, H, W)
    num = num.reshape(B, C, H, W)
    return torch.where(den == 0.0, torch.zeros_like(num), num / (den + 1e-7))

def ref_softsplat_with_holes(img, flow, metric):
    B, C, H, W = img.shape
    dev = img.device
    HW = H * W
    if B == 0 or C == 0 or H == 0 or W == 0:
        return torch.zeros_like(img), torch.zeros((B, 1, H, W), dtype=torch.bool, device=dev)
    ez = torch.exp(metric.clamp(-20.0, 20.0))
    gy = torch.arange(H, device=dev, dtype=torch.float32).view(1, 1, H, 1)
    gx = torch.arange(W, device=dev, dtype=torch.float32).view(1, 1, 1, W)
    fx = gx + flow[:, 0:1]
    fy = gy + flow[:, 1:2]
    x0 = fx.floor().to(torch.int64)
    y0 = fy.floor().to(torch.int64)
    wx1 = fx - x0.float()
    wx0 = 1.0 - wx1
    wy1 = fy - y0.float()
    wy0 = 1.0 - wy1
    num = torch.zeros((B, C, HW), dtype=torch.float32, device=dev)
    den = torch.zeros((B, 1, HW), dtype=torch.float32, device=dev)
    img_flat = img.reshape(B, C, HW)
    ez_flat = ez.reshape(B, 1, HW)
    for ox, wx in ((0, wx0), (1, wx1)):
        for oy, wy in ((0, wy0), (1, wy1)):
            tx = x0 + ox
            ty = y0 + oy
            valid = (tx >= 0) & (tx < W) & (ty >= 0) & (ty < H)
            w = (wx * wy * valid.float()).reshape(B, 1, HW) * ez_flat
            idx = (ty.clamp(0, H - 1) * W + tx.clamp(0, W - 1)).reshape(B, 1, HW)
            den.scatter_add_(2, idx, w)
            num.scatter_add_(2, idx.expand(B, C, HW), img_flat * w)
    den = den.reshape(B, 1, H, W)
    num = num.reshape(B, C, H, W)
    zero_den = (den == 0.0)
    out = torch.where(zero_den, torch.zeros_like(num), num / (den + 1e-7))
    return out, zero_den

def check_softsplat(got, ref, zero_den):
    if got.shape != ref.shape:
        return False, f"shape mismatch {got.shape} vs {ref.shape}", float("nan"), float("nan")
    if got.dtype != torch.float32:
        return False, f"dtype mismatch {got.dtype}", float("nan"), float("nan")
    if got.device != ref.device:
        return False, f"device mismatch {got.device} vs {ref.device}", float("nan"), float("nan")
    if not torch.isfinite(got).all().item():
        return False, "non-finite output", float("nan"), float("nan")
    if zero_den.any().item():
        hole_vals = got[zero_den.expand_as(got)]
        if not (hole_vals == 0.0).all().item():
            return False, f"non-zero hole pixel max={hole_vals.abs().max().item():.4e}", float("nan"), float("nan")
    if got.numel() == 0:
        return True, "empty", 0.0, 0.0
    diff = (got - ref).abs()
    max_err = diff.max().item()
    mean_err = diff.mean().item()
    if max_err > 1e-3 or math.isnan(max_err):
        return False, f"max_err={max_err:.4e}", max_err, mean_err
    return True, "ok", max_err, mean_err

def roofline_us(B, C, H, W):
    bytes_rw = B * H * W * (2 * C + 3) * 4
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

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
        from solution import video_softmax_splat_warp
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: extreme metric (+-50 clamping), out-of-bounds flow (holes -> exact 0), odd sizes
    try:
        torch.manual_seed(888)
        img_e = torch.rand((1, 3, 29, 37), dtype=torch.float32, device=dev)
        flow_e = (torch.randn((1, 2, 29, 37), dtype=torch.float32, device=dev) * 25.0)
        met_e = (torch.randn((1, 1, 29, 37), dtype=torch.float32, device=dev) * 35.0)
        ref_e, holes_e = ref_softsplat_with_holes(img_e, flow_e, met_e)
        got_e = video_softmax_splat_warp(img_e, flow_e, met_e)
        torch.npu.synchronize()
        ok_e, msg_e, _, _ = check_softsplat(got_e, ref_e, holes_e)
        if not ok_e:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"extreme_flow_metric: {msg_e}"})
            return
        # All-outside flow edge: every target pixel is a zero-denominator hole and must be exact 0.0
        img_h = torch.rand((1, 3, 17, 23), dtype=torch.float32, device=dev) + 0.5
        flow_h = torch.full((1, 2, 17, 23), 500.0, dtype=torch.float32, device=dev)
        met_h = torch.zeros((1, 1, 17, 23), dtype=torch.float32, device=dev)
        ref_h, holes_h = ref_softsplat_with_holes(img_h, flow_h, met_h)
        got_h = video_softmax_splat_warp(img_h, flow_h, met_h)
        torch.npu.synchronize()
        ok_h, msg_h, _, _ = check_softsplat(got_h, ref_h, holes_h)
        if not ok_h:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": f"all_outside_holes: {msg_h}"})
            return
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "edge_error": str(e)})
        return

    cases = [
        ("vid_b1_c3_256x256",  1, 3,  256, 256),
        ("vid_b2_c3_512x512",  2, 3,  512, 512),
        ("vid_b1_c16_256x512", 1, 16, 256, 512),
        ("vid_b1_c3_720x1280", 1, 3,  720, 1280),
        ("vid_b2_c16_384x384", 2, 16, 384, 384),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, B, C, H, W in cases:
        inp = make_softsplat_inputs(B, C, H, W, 200 + C + H, dev)
        ref, zero_den = ref_softsplat_with_holes(*inp)
        got = video_softmax_splat_warp(*inp)
        torch.npu.synchronize()
        ok_c, msg_c, max_err, mean_err = check_softsplat(got, ref, zero_den)
        if not ok_c:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": msg_c})
            return
        t_op = bench_us(lambda: video_softmax_splat_warp(*inp), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_softsplat(*inp), warmup=2, iters=8)
        roof = roofline_us(B, C, H, W)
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
