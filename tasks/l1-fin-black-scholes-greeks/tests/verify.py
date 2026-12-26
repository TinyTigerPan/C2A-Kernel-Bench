#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L1 l1-fin-black-scholes-greeks."""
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

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

BANNED_CALLS = {
    "erf", "erfc", "exp", "exp_", "log", "log_", "sqrt", "sqrt_",
    "rsqrt", "rsqrt_", "where", "norm", "ndtr", "normal",
}


def write_result(reward_num: dict, details: dict):
    with open(os.path.join(LOG_DIR, "reward.json"), "w") as f:
        json.dump(reward_num, f, indent=2)
    with open(os.path.join(LOG_DIR, "details.json"), "w") as f:
        json.dump(details, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w") as f:
        f.write(f"{float(reward_num.get('reward', 0.0)):.6f}\n")
    print(json.dumps({"reward_json": reward_num, "details": details}, indent=2))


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


def ref_eager(S, K, T, r, sigma):
    sqrtT = torch.sqrt(T)
    vol_sqrtT = sigma * sqrtT
    d1 = (torch.log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrtT
    d2 = d1 - vol_sqrtT
    inv_sqrt2 = 0.7071067811865475
    inv_sqrt2pi = 0.3989422804014327
    Nd1 = 0.5 * (1.0 + torch.erf(d1 * inv_sqrt2))
    Nd2 = 0.5 * (1.0 + torch.erf(d2 * inv_sqrt2))
    pdf_d1 = torch.exp(-0.5 * d1 * d1) * inv_sqrt2pi
    call = S * Nd1 - K * torch.exp(-r * T) * Nd2
    delta = Nd1
    gamma = pdf_d1 / (S * vol_sqrtT)
    vega = S * pdf_d1 * sqrtT
    return call, delta, gamma, vega


def make_inputs(N, seed, dev, tiny_T=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    S = 20.0 + 180.0 * torch.rand(N, generator=g)
    K = S * (0.7 + 0.6 * torch.rand(N, generator=g))
    if tiny_T:
        T = 2e-4 + 0.05 * torch.rand(N, generator=g)
    else:
        T = 0.05 + 4.95 * torch.rand(N, generator=g)
    r = 0.1 * torch.rand(N, generator=g)
    sigma = 0.05 + 0.95 * torch.rand(N, generator=g)
    return tuple(x.to(dev).contiguous() for x in (S, K, T, r, sigma))


def roofline_us(N):
    bytes_total = 9.0 * 4.0 * float(N)
    flops_total = 55.0 * float(N)
    return max(bytes_total / HBM_PEAK_BPS, flops_total / VEC_FP32_PEAK_FLOPS) * 1e6


def bench_us(fn, warmup=15, iters=50, trials=5):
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
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0},
            {"anti_cheat_msg": ac_msg},
        )
        return

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import black_scholes_greeks
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
            {"anti_cheat_msg": ac_msg, "import_error": str(e), "traceback": traceback.format_exc()},
        )
        return

    dev = torch.device("npu:0")

    # 1. Edge cases: N=0, N=1, N=1031 (prime + tiny T)
    edge_cases = [
        ("edge_n0", 0, False),
        ("edge_n1", 1, False),
        ("edge_n1031", 1031, False),
        ("edge_n1031_tinyT", 1031, True),
    ]
    for idx, (ename, N, tiny_T) in enumerate(edge_cases):
        inp = make_inputs(N, 700 + idx, dev, tiny_T=tiny_T)
        try:
            out = black_scholes_greeks(*inp)
            torch.npu.synchronize()
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e), "traceback": traceback.format_exc()},
            )
            return
        if not isinstance(out, (tuple, list)) or len(out) != 4:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": "must return 4 tensors"},
            )
            return
        for t in out:
            if t.shape != (N,) or t.dtype != torch.float32:
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": f"bad shape/dtype {t.shape}/{t.dtype}"},
                )
                return
        if N > 0:
            ref = ref_eager(*inp)
            for tag, a, b in zip(("call", "delta", "gamma", "vega"), out, ref):
                if torch.isnan(a).any().item() or torch.isinf(a).any().item():
                    write_result(
                        {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                        {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": f"NaN/Inf in {tag}"},
                    )
                    return
                if not torch.allclose(a, b, atol=1e-3, rtol=1e-3):
                    write_result(
                        {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                        {"anti_cheat_msg": ac_msg, "failed_edge": ename, "failed_output": tag,
                         "max_abs_err": (a - b).abs().max().item()},
                    )
                    return

    # 2. Hidden performance & correctness benchmark (5 option-chain sizes)
    with open("/tests/h100_baseline.json") as f:
        h100_base = json.load(f)["cases"]

    cases = [
        ("chain_64k", 65536),
        ("chain_256k", 262144),
        ("chain_1m", 1048576),
        ("chain_4m", 4194304),
        ("chain_8m", 8388608),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N) in enumerate(cases):
        inp = make_inputs(N, 1000 + idx, dev)
        ref = ref_eager(*inp)
        out = black_scholes_greeks(*inp)
        torch.npu.synchronize()
        for tag, a, b in zip(("call", "delta", "gamma", "vega"), out, ref):
            if torch.isnan(a).any().item() or torch.isinf(a).any().item():
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {"anti_cheat_msg": ac_msg, "failed_case": name, "error": f"NaN/Inf in {tag}"},
                )
                return
            if not torch.allclose(a, b, atol=1e-3, rtol=1e-3):
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {"anti_cheat_msg": ac_msg, "failed_case": name, "failed_output": tag,
                     "max_abs_err": (a - b).abs().max().item()},
                )
                return

        t_op = bench_us(lambda: black_scholes_greeks(*inp))
        t_eg = bench_us(lambda: ref_eager(*inp))
        roof = roofline_us(N)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(hr)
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
