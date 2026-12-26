#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L2 batched_jacobi_9pt_residual."""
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
    "conv2d", "unfold", "pad", "sum", "norm", "vector_norm", "sqrt", "sqrt_",
    "pow", "square", "add", "add_", "sub", "sub_", "mul", "mul_",
    "avg_pool2d", "linalg", "einsum",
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


def ref_eager(u, rhs, omega=0.8):
    if u.size(0) == 0:
        return (
            torch.empty_like(u),
            torch.empty((0,), dtype=torch.float32, device=u.device),
        )
    u_new = u.clone()
    if u.size(1) >= 3 and u.size(2) >= 3:
        card = u[:, :-2, 1:-1] + u[:, 2:, 1:-1] + u[:, 1:-1, :-2] + u[:, 1:-1, 2:]
        diag = u[:, :-2, :-2] + u[:, :-2, 2:] + u[:, 2:, :-2] + u[:, 2:, 2:]
        u_jac = (4.0 * card + diag + rhs[:, 1:-1, 1:-1]) * 0.05
        u_new[:, 1:-1, 1:-1] = (1.0 - omega) * u[:, 1:-1, 1:-1] + omega * u_jac
    diff = u_new - u
    res_l2 = torch.sqrt((diff * diff).sum(dim=(1, 2)))
    return u_new, res_l2


def roofline_us(B, H, W):
    bytes_rw = (3.0 * float(B) * H * W + float(B)) * 4.0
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
        from solution import batched_jacobi_9pt_residual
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
        ("edge_b0",      0, 16, 16, 0.80),
        ("edge_1x3x3",   1,  3,  3, 0.80),
        ("edge_3x33x65", 3, 33, 65, 0.75),
    ]
    for idx, (ename, B, H, W, omega) in enumerate(edges):
        try:
            torch.manual_seed(700 + idx)
            u = torch.randn((B, H, W), dtype=torch.float32, device=dev)
            rhs = torch.randn((B, H, W), dtype=torch.float32, device=dev) * 0.5
            ou, or_ = batched_jacobi_9pt_residual(u, rhs, omega)
            torch.npu.synchronize()
            if tuple(ou.shape) != (B, H, W) or tuple(or_.shape) != (B,) or ou.dtype != torch.float32 or or_.dtype != torch.float32:
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": f"bad shape/dtype: {ou.shape}/{ou.dtype}, {or_.shape}/{or_.dtype}"},
                )
                return
            if B > 0:
                ru, rr = ref_eager(u, rhs, omega)
                if torch.isnan(ou).any().item() or torch.isinf(ou).any().item() or torch.isnan(or_).any().item() or torch.isinf(or_).any().item():
                    write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": "NaN/Inf"})
                    return
                if not (torch.allclose(ou, ru, atol=1e-4, rtol=1e-4) and torch.allclose(or_, rr, atol=1e-3, rtol=1e-4)):
                    write_result(
                        {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                        {
                            "anti_cheat_msg": ac_msg,
                            "failed_edge": ename,
                            "du": (ou - ru).abs().max().item(),
                            "dr": (or_ - rr).abs().max().item(),
                        },
                    )
                    return
                # Verify exact Dirichlet BC preservation
                bc_ok = (
                    torch.equal(ou[:, 0, :], u[:, 0, :])
                    and torch.equal(ou[:, -1, :], u[:, -1, :])
                    and torch.equal(ou[:, :, 0], u[:, :, 0])
                    and torch.equal(ou[:, :, -1], u[:, :, -1])
                )
                if not bc_ok:
                    write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": "Dirichlet BC not preserved"})
                    return
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e), "tb": traceback.format_exc()},
            )
            return

    cases = [
        ("cfd_b16_128x128",  16,  128,  128, 0.8),
        ("cfd_b32_256x256",  32,  256,  256, 0.8),
        ("cfd_b16_512x512",  16,  512,  512, 0.8),
        ("cfd_b8_1024x1024",  8, 1024, 1024, 0.8),
        ("cfd_b32_512x512",  32,  512,  512, 0.8),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, W, omega) in enumerate(cases):
        torch.manual_seed(300 + idx)
        u = torch.randn((B, H, W), dtype=torch.float32, device=dev)
        rhs = torch.randn((B, H, W), dtype=torch.float32, device=dev) * 0.5
        ru, rr = ref_eager(u, rhs, omega)
        try:
            ou, or_ = batched_jacobi_9pt_residual(u, rhs, omega)
            torch.npu.synchronize()
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_case": name, "error": str(e), "tb": traceback.format_exc()},
            )
            return
        if torch.isnan(ou).any().item() or torch.isinf(ou).any().item() or torch.isnan(or_).any().item() or torch.isinf(or_).any().item():
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": "NaN/Inf"})
            return
        if not (torch.allclose(ou, ru, atol=1e-4, rtol=1e-4) and torch.allclose(or_, rr, atol=1e-3, rtol=1e-4)):
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {
                    "anti_cheat_msg": ac_msg,
                    "failed_case": name,
                    "du": (ou - ru).abs().max().item(),
                    "dr": (or_ - rr).abs().max().item(),
                },
            )
            return

        t_op = bench_median_us(lambda: batched_jacobi_9pt_residual(u, rhs, omega))
        t_eg = bench_median_us(lambda: ref_eager(u, rhs, omega), warmup=6, iters=20, trials=5)
        roof = roofline_us(B, H, W)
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
