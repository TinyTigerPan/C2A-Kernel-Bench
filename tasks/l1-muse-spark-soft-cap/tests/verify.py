#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L1 muse_spark_mul_tanh_soft_cap."""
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
import torch_npu  # noqa: F401

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
os.makedirs(LOG_DIR, exist_ok=True)
sys.path.insert(0, WORKSPACE)

FORBIDDEN_ATTRS = {
    "tanh", "tanh_", "exp", "exp_", "sigmoid", "sigmoid_", "div", "div_",
    "mul", "mul_", "true_divide", "npu_swiglu", "npu_gelu",
}


def write_result(payload: dict):
    with open(os.path.join(LOG_DIR, "details.json"), "w") as f:
        json.dump(payload, f, indent=2)
    numeric_rewards = {
        "reward": float(payload.get("reward", 0.0)),
        "correctness": float(payload.get("correctness", 0.0)),
        "anti_cheat_pass": 1.0 if payload.get("anti_cheat_pass", False) else 0.0,
        "geomean_speedup_vs_eager": float(payload.get("geomean_speedup_vs_eager", 0.0)),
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
            if isinstance(node, ast.Name) and node.id.startswith("aclnn"):
                return False, f"Forbidden ACLNN call in {rel}: {node.id}"
    return _c2a_ac.check_static_ext_ref(py_files, WORKSPACE)


def ref_fn(x: torch.Tensor, multiplier: float, soft_cap_temp: float) -> torch.Tensor:
    return soft_cap_temp * torch.tanh(x.float() * multiplier / soft_cap_temp)


def verify_case(fn, name: str, x: torch.Tensor, mul: float, cap: float):
    """Run NaN-poisoned correctness check with independent reference computed before invocation."""
    x_orig = x.clone()
    ref = ref_fn(x_orig, mul, cap) if x_orig.numel() > 0 else torch.empty(x.shape, device=x.device, dtype=torch.float32)

    out = torch.full(x.shape, float("nan"), device=x.device, dtype=torch.float32)
    out_ptr = out.data_ptr()
    try:
        ret = fn(out, x, mul, cap)
        torch.npu.synchronize()
    except Exception as e:
        return False, f"runtime error on {name}: {e}", traceback.format_exc(), ref

    if ret is not None:
        return False, f"unexpected non-None return on {name}: {type(ret).__name__}", None, ref
    if tuple(out.shape) != tuple(x.shape) or out.dtype != torch.float32 or out.device != x.device:
        return False, f"bad output shape/dtype/device on {name}: {tuple(out.shape)}/{out.dtype}/{out.device}", None, ref
    if out.data_ptr() != out_ptr:
        return False, f"output storage changed (not in-place) on {name}", None, ref
    if x.numel() > 0:
        if not torch.equal(x, x_orig):
            return False, f"read-only input tensor mutated on {name}", None, ref
        if not torch.isfinite(out).all().item():
            return False, f"NaN/Inf output on {name}", None, ref
        max_diff = (out - ref).abs().max().item()
        if not torch.allclose(out, ref, atol=1e-3, rtol=1e-3):
            return False, f"accuracy failed on {name}: max_diff={max_diff}", None, ref
    return True, "ok", None, ref


def bench_median_us(fn, warmup=15, iters=50, trials=5):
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
        fn = solution.muse_spark_mul_tanh_soft_cap
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"import error: {e}"})
        return

    # 1. Hidden correctness + boundary + non-32B aligned + memory poisoning tests
    correctness_cases = [
        ("empty_0x152064_bf16", (0, 152064), torch.bfloat16, 1.25, 30.0, "normal"),
        ("single_1x151937_bf16_odd", (1, 151937), torch.bfloat16, 1.25, 30.0, "normal"),
        ("unaligned_33x32003_bf16", (33, 32003), torch.bfloat16, 1.1, 30.0, "normal"),
        ("unaligned_17x4099_fp32", (17, 4099), torch.float32, 0.75, 25.0, "normal"),
        ("unaligned_7x1027_fp16", (7, 1027), torch.float16, 2.0, -15.0, "normal"),
        ("extreme_values_16x8192_fp32", (16, 8192), torch.float32, 1.5, 30.0, "extreme"),
        ("rank3_4x32x4096_bf16", (4, 32, 4096), torch.bfloat16, 0.9, 40.0, "normal"),
    ]

    for name, shape, dt, mul, cap, mode in correctness_cases:
        torch.manual_seed(1234)
        if shape[0] == 0:
            x = torch.empty(shape, device="npu:0", dtype=dt)
        elif mode == "extreme":
            x = torch.randn(*shape, device="npu:0", dtype=dt) * 1e4
            x.view(-1)[0] = 0.0
            x.view(-1)[1] = 1e6
            x.view(-1)[2] = -1e6
        else:
            x = torch.randn(*shape, device="npu:0", dtype=dt) * 12.0

        ok, msg, tb, _ = verify_case(fn, name, x, mul, cap)
        if not ok:
            res = {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": msg}
            if tb:
                res["traceback"] = tb
            write_result(res)
            return

    # 2. Hidden performance benchmark (aligned with H100 baseline cases)
    h100_map = {}
    h100_path = "/tests/h100_baseline.json"
    if os.path.isfile(h100_path):
        with open(h100_path) as f:
            for item in json.load(f).get("cases", []):
                h100_map[item["name"]] = item["h100_cuda_us"]

    perf_cases = [
        ("decode_1x152064_bf16", (1, 152064), torch.bfloat16, 1.25, 30.0),
        ("decode_16x152064_bf16", (16, 152064), torch.bfloat16, 1.25, 30.0),
        ("prefill_256x152064_bf16", (256, 152064), torch.bfloat16, 0.8, 50.0),
        ("prefill_512x128256_fp16", (512, 128256), torch.float16, 1.5, 20.0),
        ("unaligned_33x32003_bf16", (33, 32003), torch.bfloat16, 1.1, 30.0),
    ]

    per_case = []
    speedups = []
    ascend_times = []
    h100_ratios = []
    for idx, (name, shape, dt, mul, cap) in enumerate(perf_cases):
        torch.manual_seed(42 + idx)
        x = torch.randn(*shape, device="npu:0", dtype=dt) * 10.0

        # Verify correctness on EVERY perf case (NaN-poisoned, shape/dtype/device/finiteness/allclose) before timing
        ok, msg, tb, ref = verify_case(fn, f"perf:{name}", x, mul, cap)
        if not ok:
            res = {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": msg}
            if tb:
                res["traceback"] = tb
            write_result(res)
            return

        out = torch.full(shape, float("nan"), device="npu:0", dtype=torch.float32)
        t_op = bench_median_us(lambda: fn(out, x, mul, cap))
        # Spot-check timed output as well
        if not torch.isfinite(out).all().item() or not torch.allclose(out, ref, atol=1e-3, rtol=1e-3):
            write_result({
                "reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True,
                "reason": f"post-timing output check failed on {name}",
            })
            return

        t_eager = bench_median_us(lambda: ref_fn(x, mul, cap))
        sp = t_eager / t_op
        speedups.append(sp)
        ascend_times.append(t_op)
        rec = {
            "name": name,
            "ascend_op_us": round(t_op, 3),
            "ascend_eager_us": round(t_eager, 3),
            "speedup_vs_eager": round(sp, 3),
        }
        if name in h100_map:
            rec["h100_cuda_us"] = h100_map[name]
            rec["h100_over_ascend"] = round(h100_map[name] / t_op, 3)
            h100_ratios.append(h100_map[name] / t_op)
        per_case.append(rec)

    geomean_sp = math.exp(sum(math.log(s) for s in speedups) / len(speedups))
    geomean_us = math.exp(sum(math.log(t) for t in ascend_times) / len(ascend_times))
    geomean_h100_ratio = math.exp(sum(math.log(r) for r in h100_ratios) / len(h100_ratios)) if h100_ratios else 0.0

    # Continuous reward = geomean speedup vs torch_npu Eager (>=1.0 means beat eager)
    import _c2a_anticheat as _c2a_ac
    _rt_ok, _rt_msg = _c2a_ac.check_runtime_invoked()
    if not _rt_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": False, "anti_cheat_msg": _rt_msg, "reason": _rt_msg})
        return
    write_result({
        "reward": round(geomean_sp, 4),
        "correctness": 1.0,
        "anti_cheat_pass": True,
        "anti_cheat_msg": ac_msg,
        "geomean_speedup_vs_eager": round(geomean_sp, 4),
        "ascend_geomean_us": round(geomean_us, 3),
        "geomean_h100_over_ascend": round(geomean_h100_ratio, 4),
        "per_case": per_case,
    })


if __name__ == "__main__":
    main()
