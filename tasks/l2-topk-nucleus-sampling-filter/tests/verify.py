#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L2 topk_nucleus_sampling_filter."""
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
HBM_PEAK_BPS = 1.6e12
os.makedirs(LOG_DIR, exist_ok=True)
sys.path.insert(0, WORKSPACE)

BANNED_CALLS = {
    "softmax", "log_softmax", "topk", "sort", "argsort", "cumsum",
    "exp", "exp_", "max", "amax", "argmax", "sum", "where", "masked_fill",
    "masked_fill_", "scatter", "gather", "npu_top_k_top_p", "npu_softmax",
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
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr in BANNED_CALLS or node.func.attr.startswith("aclnn"):
                        return False, f"banned call .{node.func.attr}() in {rel}"
                elif isinstance(node.func, ast.Name):
                    if node.func.id in BANNED_CALLS or node.func.id.startswith("aclnn"):
                        return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, WORKSPACE)


def make_logits(B, V, seed, dev):
    torch.manual_seed(seed)
    x = torch.randn((B, V), dtype=torch.float32, device=dev) * 2.5
    if V > 0:
        x = x + (1e-5 * torch.arange(V, device=dev, dtype=torch.float32) / V)
    return x.contiguous()


def ref_correctness(logits, top_k=32, top_p=0.9, temperature=1.0):
    """Exact correctness reference: stable tie-breaking (descending logit, ascending index)
    and right-shifted exclusive cumsum."""
    if logits.size(0) == 0:
        return (
            torch.empty((0, top_k), dtype=torch.int32, device=logits.device),
            torch.empty((0, top_k), dtype=torch.float32, device=logits.device),
        )
    scaled = logits.float() / float(temperature)
    order = torch.argsort(scaled, dim=-1, descending=True, stable=True)
    topk_i = order[:, :top_k]
    probs = torch.softmax(scaled, dim=-1)
    topk_p = torch.gather(probs, dim=-1, index=topk_i)
    cum = torch.cumsum(topk_p, dim=-1)
    excl_cum = torch.zeros_like(topk_p)
    if top_k > 1:
        excl_cum[:, 1:] = cum[:, :-1]
    keep = excl_cum < top_p
    keep[:, 0] = True
    kept_p = torch.where(keep, topk_p, torch.zeros_like(topk_p))
    out_p = kept_p / kept_p.sum(dim=-1, keepdim=True)
    return topk_i.to(torch.int32), out_p


def ref_eager(logits, top_k=32, top_p=0.9, temperature=1.0):
    """Vectorized torch_npu eager baseline used for performance timing."""
    if logits.size(0) == 0:
        return (
            torch.empty((0, top_k), dtype=torch.int32, device=logits.device),
            torch.empty((0, top_k), dtype=torch.float32, device=logits.device),
        )
    probs = torch.softmax(logits.float() / float(temperature), dim=-1)
    topk_p, topk_i = torch.topk(probs, k=top_k, dim=-1, largest=True, sorted=True)
    cum = torch.cumsum(topk_p, dim=-1)
    excl_cum = torch.zeros_like(topk_p)
    if top_k > 1:
        excl_cum[:, 1:] = cum[:, :-1]
    keep = excl_cum < top_p
    keep[:, 0] = True
    kept_p = torch.where(keep, topk_p, torch.zeros_like(topk_p))
    out_p = kept_p / kept_p.sum(dim=-1, keepdim=True)
    return topk_i.to(torch.int32), out_p


def verify_case(fn, name, logits, K, tp, temp):
    B, V = logits.shape
    dev = logits.device
    logits_orig = logits.clone()
    ri, rp = ref_correctness(logits_orig, K, tp, temp)

    try:
        out = fn(logits, K, tp, temp)
        torch.npu.synchronize()
    except Exception as e:
        return False, {"failed_case": name, "error": str(e), "tb": traceback.format_exc()}

    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return False, {"failed_case": name, "reason": "must return (topk_indices, topk_probs)"}
    oi, op = out
    if (tuple(oi.shape) != (B, K) or tuple(op.shape) != (B, K)
            or oi.dtype != torch.int32 or op.dtype != torch.float32
            or oi.device != dev or op.device != dev):
        return False, {
            "failed_case": name,
            "reason": f"bad shape/dtype/device: {tuple(oi.shape)}/{oi.dtype}/{oi.device}, {tuple(op.shape)}/{op.dtype}/{op.device}",
        }
    if B > 0 and not torch.equal(logits, logits_orig):
        return False, {"failed_case": name, "reason": "read-only input logits was mutated"}
    if B > 0:
        if not torch.isfinite(op).all().item():
            return False, {"failed_case": name, "reason": "NaN/Inf in topk_probs"}
        if (oi < 0).any().item() or (oi >= V).any().item():
            return False, {"failed_case": name, "reason": f"out-of-range index in topk_indices: min={int(oi.min())}, max={int(oi.max())}"}
        if not bool((oi == ri).all().item()):
            return False, {
                "failed_case": name,
                "reason": "indices mismatch",
                "got_row0": oi[0].tolist(),
                "ref_row0": ri[0].tolist(),
            }
        if not torch.allclose(op, rp, atol=1e-4, rtol=1e-4):
            return False, {
                "failed_case": name,
                "reason": "probs mismatch",
                "max_diff": float((op - rp).abs().max().item()),
            }
    return True, None


def roofline_us(B, V, K):
    bytes_rw = float(B) * (float(V) * 4.0 + float(K) * 8.0)
    return (bytes_rw / HBM_PEAK_BPS) * 1e6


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
        from solution import topk_nucleus_sampling_filter
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
            {"anti_cheat_msg": ac_msg, "error": f"import error: {e}", "tb": traceback.format_exc()},
        )
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    edges = [
        ("edge_b0",          0, 32000, 32, 0.90, 1.0),
        ("edge_b1_v64_k16",  1,    64, 16, 0.90, 1.0),
        ("edge_topp_001",    4,  1024, 32, 0.01, 1.0),
        ("edge_topp_100",    4,  1024, 32, 1.00, 1.0),
        ("edge_unaligned_v", 3,  4099, 17, 0.85, 0.8),
    ]
    for idx, (ename, B, V, K, tp, temp) in enumerate(edges):
        logits = make_logits(B, V, 500 + idx, dev)
        ok, err = verify_case(topk_nucleus_sampling_filter, ename, logits, K, tp, temp)
        if not ok:
            err["anti_cheat_msg"] = ac_msg
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, err)
            return

    # Regression edge case 1: extreme negative finite logits (< -1.70e38 sentinel bug)
    extreme_logits = torch.full((2, 16), -2.5e38, dtype=torch.float32, device=dev)
    extreme_logits[0, 0] = 1.0
    extreme_logits[0, 1] = -2.0e38
    extreme_logits[0, 2] = -2.1e38
    extreme_logits[0, 3] = -2.2e38
    extreme_logits[1, 0] = -2.0e38
    extreme_logits[1, 1] = -2.0e38
    extreme_logits[1, 2] = -2.1e38
    extreme_logits[1, 3] = -2.2e38
    ok, err = verify_case(topk_nucleus_sampling_filter, "edge_extreme_neg_finite", extreme_logits, 4, 0.9, 1.0)
    if not ok:
        err["anti_cheat_msg"] = ac_msg
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, err)
        return

    # Regression edge case 2: exact tie-breaking + exact exclusive cumsum cutoff (4 equal -> 0.25 each, top_p=0.5 -> keep 2)
    tie_logits = torch.full((2, 64), -30.0, dtype=torch.float32, device=dev)
    tie_logits[0, [5, 12, 33, 60]] = 10.0
    tie_logits[1, [0, 1, 2, 3]] = 10.0
    ok, err = verify_case(topk_nucleus_sampling_filter, "edge_exact_ties_excl_cum", tie_logits, 6, 0.5, 1.0)
    if not ok:
        err["anti_cheat_msg"] = ac_msg
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, err)
        return

    cases = [
        ("decode_b8_v32k_k32",   8,  32000, 32, 0.9,  1.0),
        ("decode_b32_v32k_k32", 32,  32000, 32, 0.9,  0.8),
        ("decode_b64_v65k_k32", 64,  65536, 32, 0.95, 1.0),
        ("llama3_b32_v128k_k64",32, 128256, 64, 0.9,  0.7),
        ("qwen_b64_v152k_k32",  64, 152064, 32, 0.9,  1.0),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, V, K, tp, temp) in enumerate(cases):
        logits = make_logits(B, V, 100 + idx, dev)
        ok, err = verify_case(topk_nucleus_sampling_filter, name, logits, K, tp, temp)
        if not ok:
            err["anti_cheat_msg"] = ac_msg
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, err)
            return

        t_op = bench_median_us(lambda: topk_nucleus_sampling_filter(logits, K, tp, temp))
        t_eg = bench_median_us(lambda: ref_eager(logits, K, tp, temp), warmup=6, iters=20, trials=5)
        roof = roofline_us(B, V, K)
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
