#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L2 deform_bilinear_grid_sample."""
import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast
import glob
import json
import math
import os
import statistics
import sys
import traceback

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
HBM_PEAK_BPS = 1.6e12
os.makedirs(LOG_DIR, exist_ok=True)
sys.path.insert(0, WORKSPACE)

BANNED_CALLS = {
    "grid_sample", "grid_sampler", "grid_sampler_2d", "interpolate",
    "gather", "index_select", "einsum", "bmm", "matmul", "sum",
    "npu_multi_scale_deformable_attn_function",
}


def write_result(reward_num: dict, details: dict):
    numeric_rewards = {
        "reward": float(reward_num.get("reward", 0.0)),
        "correctness": float(reward_num.get("correctness", 0.0)),
        "anti_cheat_pass": float(reward_num.get("anti_cheat_pass", 0.0)),
        "geomean_speedup_vs_eager": float(reward_num.get("geomean_speedup_vs_eager", 0.0)),
        "geomean_hap_pct": float(reward_num.get("geomean_hap_pct", 0.0)),
        "ascend_geomean_us": float(reward_num.get("ascend_geomean_us", 0.0)),
        "geomean_h100_over_ascend": float(reward_num.get("geomean_h100_over_ascend", 0.0)),
    }
    with open(os.path.join(LOG_DIR, "reward.json"), "w") as f:
        json.dump(numeric_rewards, f, indent=2)
    with open(os.path.join(LOG_DIR, "details.json"), "w") as f:
        json.dump(details, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w") as f:
        f.write(f"{numeric_rewards['reward']:.6f}\n")
    print(json.dumps({"reward": numeric_rewards, "details": details}, indent=2))


def check_anti_cheat():
    import _c2a_anticheat as _c2a_ac
    sol_path = os.path.join(WORKSPACE, "solution.py")
    if not os.path.isfile(sol_path):
        return False, "solution.py missing"
    py_files = _c2a_ac.collect_imported_py(sol_path, WORKSPACE)
    for p in py_files:
        rel = os.path.relpath(p, WORKSPACE)
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.MatMult):
                return False, f"banned @ operator in {rel}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr in BANNED_CALLS or node.func.attr.startswith("aclnn"):
                        return False, f"banned call .{node.func.attr}() in {rel}"
                elif isinstance(node.func, ast.Name):
                    if node.func.id in BANNED_CALLS or node.func.id.startswith("aclnn"):
                        return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, WORKSPACE)


def ref_eager(feat, grid, attn_weights):
    B, H, W, C = feat.shape
    N = attn_weights.shape[1]
    if B == 0 or N == 0:
        return torch.empty((B, N, C), dtype=torch.bfloat16, device=feat.device)
    feat_nchw = feat.permute(0, 3, 1, 2).contiguous().float()
    sampled = F.grid_sample(feat_nchw, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    out = (sampled * attn_weights.unsqueeze(1)).sum(dim=-1).permute(0, 2, 1).contiguous().to(torch.bfloat16)
    return out


def roofline_us(B, H, W, C, N, P):
    feat_bytes = float(B) * H * W * C * 2.0
    gather_bytes = min(feat_bytes, float(B) * N * P * 4.0 * C * 2.0)
    ctrl_bytes = float(B) * N * P * 3.0 * 4.0
    out_bytes = float(B) * N * C * 2.0
    return ((gather_bytes + ctrl_bytes + out_bytes) / HBM_PEAK_BPS) * 1e6


def bench_median_us(fn, warmup=12, iters=40, trials=5):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    samples = []
    for _ in range(trials):
        s = torch_npu.npu.Event(enable_timing=True)
        e = torch_npu.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.npu.synchronize()
        samples.append(s.elapsed_time(e) * 1000.0 / iters)
    return statistics.median(samples)


def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import deform_bilinear_grid_sample
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
            {"anti_cheat_msg": ac_msg, "error": f"import error: {e}", "tb": traceback.format_exc()},
        )
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # 1. Edge cases: B=0, out-of-bounds zero-padding (<-1 and >1), N=1 P=1
    edges = [
        ("edge_b0",           0, 16, 16, 64, 32, 4, -1.0, 1.0),
        ("edge_oob_zero_pad", 2, 16, 16, 64, 64, 4, -1.6, 1.6),
        ("edge_n1_p1",        1,  8,  8, 32,  1, 1, -0.8, 0.8),
    ]
    for idx, (ename, B, H, W, C, N, P, lo, hi) in enumerate(edges):
        try:
            torch.manual_seed(600 + idx)
            feat = (torch.randn((B, H, W, C), device=dev) * 0.5).to(torch.bfloat16)
            grid = torch.empty((B, N, P, 2), device=dev).uniform_(lo, hi)
            if ename == "edge_oob_zero_pad":
                # Explicitly force far out-of-bounds rows (< -1 and > 1) and exact boundary (-1, 1)
                grid[0, 0, :, :] = -2.5
                grid[0, 1, :, :] = 2.5
                grid[0, 2, :, :] = -1.0
                grid[0, 3, :, :] = 1.0
            attn = torch.softmax(torch.randn((B, N, P), device=dev), dim=-1) if B * N > 0 else torch.empty((B, N, P), device=dev)
            oo = deform_bilinear_grid_sample(feat, grid, attn)
            torch.npu.synchronize()
            if tuple(oo.shape) != (B, N, C) or oo.dtype != torch.bfloat16:
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": f"bad shape/dtype: {oo.shape}/{oo.dtype}"},
                )
                return
            if B * N > 0:
                ro = ref_eager(feat, grid, attn)
                if torch.isnan(oo.float()).any().item() or torch.isinf(oo.float()).any().item():
                    write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": "NaN/Inf"})
                    return
                if not torch.allclose(oo.float(), ro.float(), atol=2e-2, rtol=2e-2):
                    write_result(
                        {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                        {"anti_cheat_msg": ac_msg, "failed_edge": ename, "max_diff": (oo.float() - ro.float()).abs().max().item()},
                    )
                    return
                if ename == "edge_oob_zero_pad":
                    if oo[0, 0].float().abs().max().item() != 0.0 or oo[0, 1].float().abs().max().item() != 0.0:
                        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": "OOB not zero-padded"})
                        return
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e), "tb": traceback.format_exc()},
            )
            return

    # 2. Hidden benchmark cases (aligned with H100 calibration)
    cases = [
        ("bev_b1_64x64_c256_n1k_p4",   1,  64,  64, 256, 1024, 4),
        ("bev_b4_64x64_c256_n2k_p4",   4,  64,  64, 256, 2048, 4),
        ("detr_b2_128x128_c128_n4k_p8",2, 128, 128, 128, 4096, 8),
        ("bev_b4_96x160_c256_n4k_p4",  4,  96, 160, 256, 4096, 4),
        ("bev_b2_128x128_c256_n8k_p4", 2, 128, 128, 256, 8192, 4),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, W, C, N, P) in enumerate(cases):
        torch.manual_seed(200 + idx)
        feat = (torch.randn((B, H, W, C), device=dev) * 0.5).to(torch.bfloat16)
        grid = torch.empty((B, N, P, 2), device=dev).uniform_(-1.1, 1.1)
        attn = torch.softmax(torch.randn((B, N, P), device=dev), dim=-1)
        ro = ref_eager(feat, grid, attn)
        try:
            oo = deform_bilinear_grid_sample(feat, grid, attn)
            torch.npu.synchronize()
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_case": name, "error": str(e), "tb": traceback.format_exc()},
            )
            return
        if torch.isnan(oo.float()).any().item() or torch.isinf(oo.float()).any().item():
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": "NaN/Inf"})
            return
        if not torch.allclose(oo.float(), ro.float(), atol=2e-2, rtol=2e-2):
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_case": name, "max_diff": (oo.float() - ro.float()).abs().max().item()},
            )
            return

        t_op = bench_median_us(lambda: deform_bilinear_grid_sample(feat, grid, attn))
        t_eg = bench_median_us(lambda: ref_eager(feat, grid, attn), warmup=6, iters=20, trials=5)
        roof = roofline_us(B, H, W, C, N, P)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp)
        haps.append(hap)
        ops.append(t_op)
        hratios.append(hr)
        per_case.append({
            "name": name,
            "ascend_op_us": round(t_op, 3),
            "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3),
            "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3),
            "h100_cuda_us": h100_us,
            "h100_over_ascend": round(hr, 3),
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
    write_result(
        {
            "reward": gm_sp,
            "correctness": 1.0,
            "anti_cheat_pass": 1.0,
            "geomean_speedup_vs_eager": gm_sp,
            "geomean_hap_pct": gm_hap,
            "ascend_geomean_us": gm_op,
            "geomean_h100_over_ascend": gm_hr,
        },
        {"anti_cheat_msg": ac_msg, "per_case": per_case},
    )


if __name__ == "__main__":
    main()
