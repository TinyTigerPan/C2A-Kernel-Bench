#!/usr/bin/env python3
"""Anti-cheat, correctness, speedup, and Roofline HAP verifier for L3 qwen4_exp_hc_up_gate_mix."""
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
os.makedirs(LOG_DIR, exist_ok=True)
sys.path.insert(0, WORKSPACE)

PEAK_HBM_BPS = 1.6e12
PEAK_CUBE_FLOPS = 313e12

FORBIDDEN_ATTRS = {
    "matmul", "mm", "bmm", "addmm", "linear", "einsum", "sigmoid", "sigmoid_",
    "exp", "exp_", "tanh", "tanh_", "npu_linear",
}


def write_result(payload: dict):
    with open(os.path.join(LOG_DIR, "details.json"), "w") as f:
        json.dump(payload, f, indent=2)
    numeric_rewards = {
        "reward": float(payload.get("reward", 0.0)),
        "correctness": float(payload.get("correctness", 0.0)),
        "anti_cheat_pass": 1.0 if payload.get("anti_cheat_pass", False) else 0.0,
        "geomean_speedup_vs_eager": float(payload.get("geomean_speedup_vs_eager", 0.0)),
        "geomean_hap_pct": float(payload.get("geomean_hap_pct", 0.0)),
        "ascend_geomean_us": float(payload.get("ascend_geomean_us", 0.0)),
        "geomean_h100_over_ascend": float(payload.get("geomean_h100_over_ascend", 0.0)),
    }
    with open(os.path.join(LOG_DIR, "reward.json"), "w") as f:
        json.dump(numeric_rewards, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w") as f:
        f.write(f"{numeric_rewards['reward']:.6f}\n")
    print(json.dumps(payload, indent=2))


def audit_anti_cheat():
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
            if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
                return False, f"Forbidden PyTorch/NPU op call in {rel}: .{node.attr}"
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
                return False, f"Forbidden @ operator in {rel}"
            if isinstance(node, ast.Name) and node.id.startswith("aclnn"):
                return False, f"Forbidden ACLNN call in {rel}: {node.id}"
    return _c2a_ac.check_static_ext_ref(py_files, WORKSPACE)


def ref_fn(lowrank, xn, w_up):
    M, R = lowrank.shape
    H = xn.shape[1] // 4
    gate = torch.sigmoid(F.linear(lowrank.float(), w_up.float()))
    out = (gate.view(M, 4, H) * xn.float().view(M, 4, H)).sum(dim=1) * 0.25
    return out.to(torch.bfloat16)


def roofline_us(M: int, H: int, R: int) -> float:
    min_bytes = (M * R + 4 * H * R + M * 4 * H + M * H) * 2
    flops = 2 * M * 4 * H * R
    return max(min_bytes / PEAK_HBM_BPS, flops / PEAK_CUBE_FLOPS) * 1e6


def bench_median_us(fn, warmup=5, iters=20, trials=3):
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
    ac_ok, ac_msg = audit_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": False, "reason": ac_msg})
        return

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        import solution
        fn = solution.qwen4_exp_hc_up_gate_mix
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"import error: {e}"})
        return

    corr_cases = [
        ("empty_0_H2560_R320", 0, 2560, 320, 0),
        ("single_1_H2560_R320", 1, 2560, 320, 0),
        ("odd_17_H2560_R320", 17, 2560, 320, 0),
        ("strided_33_H2048_R256", 33, 2048, 256, 16),
        ("odd_333_H2560_R320", 333, 2560, 320, 0),
    ]
    for name, M, H, R, pad_cols in corr_cases:
        torch.manual_seed(100 + M)
        w_up = torch.randn(4 * H, R, device="npu:0", dtype=torch.bfloat16) * (1.0 / (R ** 0.5))
        if M == 0:
            lowrank = torch.empty((0, R), device="npu:0", dtype=torch.bfloat16)
            xn = torch.empty((0, 4 * H), device="npu:0", dtype=torch.bfloat16)
            out = torch.empty((0, H), device="npu:0", dtype=torch.bfloat16)
        else:
            lr_buf = torch.randn(M, R + pad_cols, device="npu:0", dtype=torch.bfloat16) * 0.6
            xn_buf = torch.randn(M, 4 * H + pad_cols, device="npu:0", dtype=torch.bfloat16) * 0.6
            out_buf = torch.full((M, H + pad_cols), float("nan"), device="npu:0", dtype=torch.bfloat16)
            lowrank = lr_buf[:, :R]
            xn = xn_buf[:, :4 * H]
            out = out_buf[:, :H]
        try:
            fn(out, lowrank, xn, w_up)
            torch.npu.synchronize()
        except Exception as e:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"runtime error on {name}: {e}", "traceback": traceback.format_exc()})
            return

        if M > 0:
            ref = ref_fn(lowrank, xn, w_up)
            if torch.isnan(out).any().item() or torch.isinf(out).any().item():
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"NaN/Inf on {name}"})
                return
            diff = (out.float() - ref.float()).abs().max().item()
            if not torch.allclose(out.float(), ref.float(), atol=2e-2, rtol=2e-2):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"accuracy failed on {name}: max_diff={diff}"})
                return

    h100_map = {}
    if os.path.isfile("/tests/h100_baseline.json"):
        with open("/tests/h100_baseline.json") as f:
            for item in json.load(f).get("cases", []):
                h100_map[item["name"]] = item["h100_cuda_us"]

    perf_cases = [
        ("decode_16_H2560_R320", 16, 2560, 320),
        ("decode_64_H2560_R320", 64, 2560, 320),
        ("prefill_512_H2560_R320", 512, 2560, 320),
        ("prefill_2048_H2560_R320", 2048, 2560, 320),
        ("prefill_1024_H2048_R256", 1024, 2048, 256),
    ]

    per_case, speedups, haps, ascend_us, h100_ratios = [], [], [], [], []
    for name, M, H, R in perf_cases:
        torch.manual_seed(42)
        lowrank = torch.randn(M, R, device="npu:0", dtype=torch.bfloat16) * 0.5
        xn = torch.randn(M, 4 * H, device="npu:0", dtype=torch.bfloat16) * 0.5
        w_up = torch.randn(4 * H, R, device="npu:0", dtype=torch.bfloat16) * (1.0 / (R ** 0.5))
        out = torch.empty(M, H, device="npu:0", dtype=torch.bfloat16)
        iters = 5 if M >= 1024 else 15
        t_op = bench_median_us(lambda: fn(out, lowrank, xn, w_up), warmup=3, iters=iters, trials=3)
        t_eager = bench_median_us(lambda: ref_fn(lowrank, xn, w_up), warmup=3, iters=iters, trials=3)
        t_roof = roofline_us(M, H, R)
        sp = t_eager / t_op
        hap = min(1.0, t_roof / t_op)
        speedups.append(sp)
        haps.append(max(hap, 1e-6))
        ascend_us.append(t_op)
        rec = {
            "name": name,
            "ascend_op_us": round(t_op, 3),
            "ascend_eager_us": round(t_eager, 3),
            "roofline_us": round(t_roof, 3),
            "hap_pct": round(hap * 100.0, 2),
            "speedup_vs_eager": round(sp, 3),
        }
        if name in h100_map:
            rec["h100_cuda_us"] = h100_map[name]
            rec["h100_over_ascend"] = round(h100_map[name] / t_op, 3)
            h100_ratios.append(h100_map[name] / t_op)
        per_case.append(rec)

    gm_sp = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    gm_hap = math.exp(sum(math.log(h) for h in haps) / len(haps)) * 100.0
    gm_us = math.exp(sum(math.log(t) for t in ascend_us) / len(ascend_us))
    gm_h100 = math.exp(sum(math.log(r) for r in h100_ratios) / len(h100_ratios)) if h100_ratios else 0.0

    import _c2a_anticheat as _c2a_ac
    _rt_ok, _rt_msg = _c2a_ac.check_runtime_invoked()
    if not _rt_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": False, "anti_cheat_msg": _rt_msg, "reason": _rt_msg})
        return
    write_result({
        "reward": round(gm_sp, 4),
        "correctness": 1.0,
        "anti_cheat_pass": True,
        "anti_cheat_msg": ac_msg,
        "geomean_speedup_vs_eager": round(gm_sp, 4),
        "geomean_hap_pct": round(gm_hap, 2),
        "ascend_geomean_us": round(gm_us, 3),
        "geomean_h100_over_ascend": round(gm_h100, 4),
        "per_case": per_case,
    })


if __name__ == "__main__":
    main()
