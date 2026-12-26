#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L2 muse_spark_routing."""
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
    "sigmoid", "sigmoid_", "topk", "argsort", "sort", "exp", "exp_",
    "gather", "where", "npu_moe_gating_top_k", "npu_moe_gating_top_k_softmax",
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


def ref_fn(logits, bias, multiplier, route_scale, division_eps, is_padding=None, id_dtype=torch.int32):
    score = torch.sigmoid(logits.float() * multiplier)
    key = score + bias.float().unsqueeze(0)
    order = torch.argsort(key, dim=-1, descending=True, stable=True)
    topk_ids = order[:, :8].to(id_dtype)
    sel_score = torch.gather(score, 1, topk_ids.long())
    denom = sel_score.sum(dim=-1, keepdim=True) + division_eps
    topk_weights = sel_score * (route_scale / denom)
    if is_padding is not None:
        mask = is_padding.unsqueeze(-1)
        topk_ids = torch.where(mask, torch.full_like(topk_ids, -1), topk_ids)
        topk_weights = torch.where(mask, torch.zeros_like(topk_weights), topk_weights)
    return topk_weights, topk_ids


def verify_case(fn, name, logits, bias, mul, rs, eps, is_pad, id_dt):
    """Run poisoned correctness check with independent reference computed before invocation."""
    t = logits.size(0)
    dev = logits.device
    logits_orig = logits.clone()
    bias_orig = bias.clone()
    pad_orig = is_pad.clone() if is_pad is not None else None

    if t > 0:
        ref_w, ref_id = ref_fn(logits_orig, bias_orig, mul, rs, eps, pad_orig, id_dtype=id_dt)
    else:
        ref_w = torch.empty((0, 8), device=dev, dtype=torch.float32)
        ref_id = torch.empty((0, 8), device=dev, dtype=id_dt)

    out_w = torch.full((t, 8), float("nan"), device=dev, dtype=torch.float32)
    out_id = torch.full((t, 8), -999, device=dev, dtype=id_dt)
    out_w_ptr = out_w.data_ptr()
    out_id_ptr = out_id.data_ptr()

    try:
        ret = fn(out_w, out_id, logits, bias, mul, rs, eps, is_pad)
        torch.npu.synchronize()
    except Exception as e:
        return False, f"runtime error on {name}: {e}", traceback.format_exc(), ref_w, ref_id

    if ret is not None:
        return False, f"unexpected non-None return on {name}: {type(ret).__name__}", None, ref_w, ref_id
    if tuple(out_w.shape) != (t, 8) or out_w.dtype != torch.float32 or out_w.device != dev:
        return False, f"bad out_w shape/dtype/device on {name}: {tuple(out_w.shape)}/{out_w.dtype}/{out_w.device}", None, ref_w, ref_id
    if tuple(out_id.shape) != (t, 8) or out_id.dtype != id_dt or out_id.device != dev:
        return False, f"bad out_id shape/dtype/device on {name}: {tuple(out_id.shape)}/{out_id.dtype}/{out_id.device}", None, ref_w, ref_id
    if out_w.data_ptr() != out_w_ptr or out_id.data_ptr() != out_id_ptr:
        return False, f"output storage changed (not in-place) on {name}", None, ref_w, ref_id

    if not torch.equal(bias, bias_orig):
        return False, f"read-only bias mutated on {name}", None, ref_w, ref_id
    if t > 0:
        if not torch.equal(logits, logits_orig):
            return False, f"read-only logits mutated on {name}", None, ref_w, ref_id
        if is_pad is not None and not torch.equal(is_pad, pad_orig):
            return False, f"read-only is_padding mutated on {name}", None, ref_w, ref_id
        if not torch.isfinite(out_w).all().item():
            return False, f"NaN/Inf weights on {name}", None, ref_w, ref_id
        if not (out_id == ref_id).all().item():
            return False, f"topk_ids mismatch on {name}", None, ref_w, ref_id
        max_diff = (out_w - ref_w).abs().max().item()
        if not torch.allclose(out_w, ref_w, atol=1e-3, rtol=1e-3):
            return False, f"weights mismatch on {name}: max_diff={max_diff}", None, ref_w, ref_id
    return True, "ok", None, ref_w, ref_id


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
        fn = solution.muse_spark_routing
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"import error: {e}"})
        return

    # 1. Hidden correctness + tie-break + non-contiguous stride + int64 + varied params + memory poisoning
    correctness_tests = [
        # (name, t, mode, pad_mode, id_dt, row_stride, mul, rs, eps)
        ("empty_0x256", 0, "normal", None, torch.int32, 256, 1.1, 2.5, 1e-6),
        ("true_all_tied_16x256", 16, "true_all_tied", None, torch.int32, 256, 1.0, 2.0, 1e-5),
        ("clustered_tied_32x256", 32, "tied", None, torch.int32, 256, 1.1, 2.5, 1e-6),
        ("all_padding_16x256", 16, "normal", "all", torch.int32, 256, 0.85, 3.0, 1e-4),
        ("neg_mul_eps_64x256", 64, "normal", "mixed", torch.int32, 256, -0.75, 1.7, 5e-4),
        ("int64_ids_128x256_pad", 128, "normal", "mixed", torch.int64, 256, 1.3, 2.2, 2e-5),
        ("strided_rows_65x260_pad", 65, "normal", "mixed", torch.int32, 260, 0.95, 1.9, 1e-6),
        ("unaligned_3777x256_pad", 3777, "normal", "mixed", torch.int32, 256, 1.1, 2.5, 1e-6),
    ]

    for idx, (name, t, mode, pad_mode, id_dt, row_stride, mul, rs, eps) in enumerate(correctness_tests):
        torch.manual_seed(2026 + idx)
        if t == 0:
            logits = torch.empty((0, 256), device="npu:0", dtype=torch.float32)
            bias = torch.zeros(256, device="npu:0", dtype=torch.float32)
            is_pad = None
        else:
            buf = torch.randn(t, row_stride, device="npu:0", dtype=torch.float32) * 2.0
            logits = buf[:, :256]
            if mode == "true_all_tied":
                logits.fill_(0.25)
                bias = torch.full((256,), 0.5, device="npu:0", dtype=torch.float32)
            elif mode == "tied":
                logits.fill_(0.5)
                bias = torch.zeros(256, device="npu:0", dtype=torch.float32)
                # Create tie clusters at indices 10, 50, 130, 200
                bias[[10, 50, 130, 200]] = 1.0
                bias[[5, 128, 255]] = 2.0
            else:
                bias = torch.randn(256, device="npu:0", dtype=torch.float32) * 0.5
            if pad_mode == "all":
                is_pad = torch.ones(t, device="npu:0", dtype=torch.bool)
            elif pad_mode == "mixed":
                is_pad = torch.rand(t, device="npu:0") < 0.2
            else:
                is_pad = None

        ok, msg, tb, _, _ = verify_case(fn, name, logits, bias, mul, rs, eps, is_pad, id_dt)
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
        ("decode_1x256", 1, 0.0, 1.0, 2.5, 1e-6),
        ("decode_64x256_pad", 64, 0.25, 1.2, 2.0, 1e-6),
        ("prefill_2048x256", 2048, 0.0, 1.0, 2.5, 1e-6),
        ("prefill_8192x256_pad", 8192, 0.1, 0.9, 1.8, 1e-6),
        ("unaligned_3777x256_pad", 3777, 0.15, 1.1, 2.5, 1e-6),
    ]

    per_case = []
    speedups = []
    ascend_times = []
    h100_ratios = []
    for idx, (name, t, pr, mul, rs, eps) in enumerate(perf_cases):
        torch.manual_seed(42 + idx)
        logits = torch.randn(t, 256, device="npu:0", dtype=torch.float32) * 2.0
        bias = torch.randn(256, device="npu:0", dtype=torch.float32) * 0.5
        is_pad = (torch.rand(t, device="npu:0") < pr) if pr > 0 else None

        # Verify correctness on EVERY perf case before timing
        ok, msg, tb, ref_w, ref_id = verify_case(fn, f"perf:{name}", logits, bias, mul, rs, eps, is_pad, torch.int32)
        if not ok:
            res = {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": msg}
            if tb:
                res["traceback"] = tb
            write_result(res)
            return

        out_w = torch.full((t, 8), float("nan"), device="npu:0", dtype=torch.float32)
        out_id = torch.full((t, 8), -999, device="npu:0", dtype=torch.int32)
        t_op = bench_median_us(lambda: fn(out_w, out_id, logits, bias, mul, rs, eps, is_pad))
        # Spot-check timed output
        if (not torch.isfinite(out_w).all().item()
                or not (out_id == ref_id).all().item()
                or not torch.allclose(out_w, ref_w, atol=1e-3, rtol=1e-3)):
            write_result({
                "reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True,
                "reason": f"post-timing output check failed on {name}",
            })
            return

        t_eager = bench_median_us(lambda: ref_fn(logits, bias, mul, rs, eps, is_pad))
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
