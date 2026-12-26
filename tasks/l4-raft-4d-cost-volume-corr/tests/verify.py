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
    banned = {"bmm", "conv2d", "einsum", "grid_sample", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "unfold"}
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

def make_raft(B, H, W, C, r, seed, dev, oob_scale=3.5):
    g = torch.Generator(device="cpu").manual_seed(seed)
    f1 = torch.randn((B, H, W, C), generator=g, dtype=torch.float32) * 0.5
    f2_0 = torch.randn((B, H, W, C), generator=g, dtype=torch.float32) * 0.5
    f2_1 = torch.randn((B, H // 2, W // 2, C), generator=g, dtype=torch.float32) * 0.5
    f2_2 = torch.randn((B, H // 4, W // 4, C), generator=g, dtype=torch.float32) * 0.5
    f2_3 = torch.randn((B, H // 8, W // 8, C), generator=g, dtype=torch.float32) * 0.5
    ys = torch.arange(H, dtype=torch.float32).view(1, H, 1).expand(B, H, W)
    xs = torch.arange(W, dtype=torch.float32).view(1, 1, W).expand(B, H, W)
    flow = torch.randn((B, H, W, 2), generator=g, dtype=torch.float32) * oob_scale
    coords = torch.stack([xs, ys], dim=-1) + flow
    return tuple(t.to(dev).contiguous() for t in (f1, f2_0, f2_1, f2_2, f2_3, coords))

def ref_eager(f1, f2_0, f2_1, f2_2, f2_3, coords, radius=4):
    B, H, W, C = f1.shape
    K = 2 * radius + 1
    P = K * K
    inv_sqrt_c = 1.0 / math.sqrt(C)
    pyrs = [f2_0, f2_1, f2_2, f2_3]
    offs = torch.arange(-radius, radius + 1, device=f1.device, dtype=torch.float32)
    dy, dx = torch.meshgrid(offs, offs, indexing="ij")
    dx_f = dx.reshape(1, 1, 1, P)
    dy_f = dy.reshape(1, 1, 1, P)
    b_idx = torch.arange(B, device=f1.device, dtype=torch.long).view(B, 1, 1, 1)
    outs = []
    for lvl, f2 in enumerate(pyrs):
        Hl, Wl = f2.shape[1], f2.shape[2]
        scale = 1.0 / (2 ** lvl)
        gx = coords[..., 0:1] * scale + dx_f
        gy = coords[..., 1:2] * scale + dy_f
        x0 = torch.floor(gx).long()
        y0 = torch.floor(gy).long()
        fx = gx - x0.float()
        fy = gy - y0.float()
        x1, y1 = x0 + 1, y0 + 1
        acc = torch.zeros((B, H, W, P), device=f1.device, dtype=torch.float32)
        for yi, xi, wi in [(y0, x0, (1-fy)*(1-fx)), (y0, x1, (1-fy)*fx), (y1, x0, fy*(1-fx)), (y1, x1, fy*fx)]:
            valid = (yi >= 0) & (yi < Hl) & (xi >= 0) & (xi < Wl)
            gathered = f2[b_idx, yi.clamp(0, Hl - 1), xi.clamp(0, Wl - 1)]
            dots = (gathered * f1.unsqueeze(3)).sum(dim=-1) * inv_sqrt_c
            acc = acc + wi * torch.where(valid, dots, torch.zeros_like(dots))
        outs.append(acc)
    return torch.cat(outs, dim=-1)

def roofline_us(B, H, W, C, r):
    npix = float(B * H * W)
    K = 2 * r + 1
    P = K * K
    bytes_rw = npix * ((1.0 + 1.328125) * C + 2.0 + 4.0 * P) * 4.0
    flops = npix * 4.0 * ((K + 1) * (K + 1) * 2.0 * C + P * 7.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=12):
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
        from solution import raft_4d_cost_volume_corr
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, H, W, C, r, oob in [
        ("edge_small_r2", 1, 8, 8, 64, 2, 3.0),
        ("edge_oob_heavy", 1, 8, 8, 128, 4, 25.0),
    ]:
        inp = make_raft(B, H, W, C, r, 101 + C, dev, oob_scale=oob)
        ref = ref_eager(*inp, r)
        op = raft_4d_cost_volume_corr(*inp, r)
        torch.npu.synchronize()
        if not torch.allclose(op, ref, atol=2e-3, rtol=2e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "max_err": (op - ref).abs().max().item(),
            })
            return

    cases = [
        ("raft_sintel_b1_32x48_c128_r4", 1, 32, 48, 128, 4),
        ("raft_kitti_b1_48x64_c128_r4",  1, 48, 64, 128, 4),
        ("raft_hd_b2_48x64_c256_r4",     2, 48, 64, 256, 4),
        ("raft_b2_64x64_c128_r4",        2, 64, 64, 128, 4),
        ("raft_b1_64x80_c256_r4",        1, 64, 80, 256, 4),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, W, C, r) in enumerate(cases):
        inp = make_raft(B, H, W, C, r, 2026 + idx, dev)
        ref = ref_eager(*inp, r)
        op = raft_4d_cost_volume_corr(*inp, r)
        torch.npu.synchronize()
        if not torch.allclose(op, ref, atol=2e-3, rtol=2e-3):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_err": (op - ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: raft_4d_cost_volume_corr(*inp, r), warmup=4, iters=12)
        t_eg = bench_us(lambda: ref_eager(*inp, r), warmup=2, iters=6)
        roof = roofline_us(B, H, W, C, r)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(hr)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(hr, 3),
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
