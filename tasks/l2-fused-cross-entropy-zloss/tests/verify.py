#!/usr/bin/env python3
"""Anti-cheat & continuous performance verifier for L2 l2-fused-cross-entropy-zloss."""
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

BANNED_CALLS = {
    "cross_entropy", "log_softmax", "softmax", "logsumexp", "nll_loss",
    "exp", "exp_", "log", "log_", "npu_cross_entropy",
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


def ref_eager(logits, targets, z_loss_weight=1e-4, ignore_index=-100):
    M, V = logits.shape
    if M == 0:
        z = torch.empty((0,), dtype=torch.float32, device=logits.device)
        return z, z.clone()
    lf = logits.float()
    lse = torch.logsumexp(lf, dim=-1)
    valid = targets != ignore_index
    safe_t = torch.where(valid, targets, torch.zeros_like(targets))
    tgt_logit = lf.gather(1, safe_t.unsqueeze(1)).squeeze(1)
    loss = (lse - tgt_logit) + z_loss_weight * (lse * lse)
    loss = torch.where(valid, loss, torch.zeros_like(loss))
    lse = torch.where(valid, lse, torch.zeros_like(lse))
    return loss, lse


def make_inputs(M, V, seed, dev, ignore_ratio=0.05, ignore_index=-100, shift=0.0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    logits = (torch.randn(M, V, generator=g) * 2.5 + shift).to(torch.bfloat16).to(dev).contiguous()
    targets = torch.randint(0, max(V, 1), (M,), generator=g, dtype=torch.int64)
    if M > 0:
        if ignore_ratio >= 1.0:
            targets.fill_(ignore_index)
        elif ignore_ratio > 0.0:
            m = torch.rand(M, generator=g) < ignore_ratio
            targets[m] = ignore_index
    # Produce targets on NPU to test GM coherency (DataCopyPad requirement)
    targets = (targets.to(dev) + 0).contiguous()
    return logits, targets


def roofline_us(M, V):
    n_bytes = float(M) * float(V) * 2.0 + float(M) * 16.0
    return (n_bytes / HBM_PEAK_BPS) * 1e6


def bench_us(fn, warmup=10, iters=30, trials=5):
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
        from solution import fused_cross_entropy_zloss
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
            {"anti_cheat_msg": ac_msg, "import_error": str(e), "traceback": traceback.format_exc()},
        )
        return

    dev = torch.device("npu:0")

    # 1. Edge cases: M=0, M=1, all ignore_index, mixed ignore_index, V=1003 unaligned, shifted logits
    edge_cases = [
        ("edge_m0",               0, 32000, 0.0,  1e-4, -100,  0.0),
        ("edge_m1",               1, 32000, 0.0,  1e-4, -100,  0.0),
        ("edge_all_ignore",      32,  4096, 1.0,  1e-4, -100,  0.0),
        ("edge_mixed_ignore_c1", 64,  4096, 0.35, 2e-4,   -1, 40.0),
        ("edge_v1003_unaligned", 37,  1003, 0.20, 1e-4, -100, -30.0),
    ]
    for idx, (ename, M, V, ir, zw, ign, sh) in enumerate(edge_cases):
        logits, targets = make_inputs(M, V, 800 + idx, dev, ignore_ratio=ir, ignore_index=ign, shift=sh)
        try:
            out = fused_cross_entropy_zloss(logits, targets, z_loss_weight=zw, ignore_index=ign)
            torch.npu.synchronize()
        except Exception as e:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": str(e), "traceback": traceback.format_exc()},
            )
            return
        if not isinstance(out, (tuple, list)) or len(out) != 2:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": "must return 2 tensors"},
            )
            return
        oloss, olse = out
        if oloss.shape != (M,) or olse.shape != (M,) or oloss.dtype != torch.float32 or olse.dtype != torch.float32:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": f"bad shape/dtype {oloss.shape}/{oloss.dtype}"},
            )
            return
        if M > 0:
            rloss, rlse = ref_eager(logits, targets, zw, ign)
            if torch.isnan(oloss).any().item() or torch.isinf(oloss).any().item() or torch.isnan(olse).any().item() or torch.isinf(olse).any().item():
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": "NaN/Inf in output"},
                )
                return
            ign_mask = targets == ign
            if ign_mask.any():
                if not ((oloss[ign_mask] == 0.0).all().item() and (olse[ign_mask] == 0.0).all().item()):
                    write_result(
                        {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                        {"anti_cheat_msg": ac_msg, "failed_edge": ename, "error": "non-zero output on ignore_index row"},
                    )
                    return
            if not (torch.allclose(oloss, rloss, atol=1e-3, rtol=1e-3) and torch.allclose(olse, rlse, atol=1e-3, rtol=1e-3)):
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {"anti_cheat_msg": ac_msg, "failed_edge": ename,
                     "d_loss": (oloss - rloss).abs().max().item(),
                     "d_lse": (olse - rlse).abs().max().item()},
                )
                return

    # 2. Hidden performance & correctness benchmark (5 large-vocab LLM training shapes)
    with open("/tests/h100_baseline.json") as f:
        h100_base = json.load(f)["cases"]

    cases = [
        ("llama32k_m16_v32000",   16,  32000),
        ("llama32k_m128_v32000", 128,  32000),
        ("gpt64k_m256_v65536",   256,  65536),
        ("llama3_m512_v128256",  512, 128256),
        ("qwen25_m256_v152064",  256, 152064),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, V) in enumerate(cases):
        logits, targets = make_inputs(M, V, 3000 + idx, dev)
        rloss, rlse = ref_eager(logits, targets, 1e-4, -100)
        oloss, olse = fused_cross_entropy_zloss(logits, targets, 1e-4, -100)
        torch.npu.synchronize()
        if not (torch.allclose(oloss, rloss, atol=1e-3, rtol=1e-3) and torch.allclose(olse, rlse, atol=1e-3, rtol=1e-3)):
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_case": name,
                 "d_loss": (oloss - rloss).abs().max().item(),
                 "d_lse": (olse - rlse).abs().max().item()},
            )
            return

        t_op = bench_us(lambda: fused_cross_entropy_zloss(logits, targets, 1e-4, -100))
        t_eg = bench_us(lambda: ref_eager(logits, targets, 1e-4, -100), warmup=5, iters=15)
        roof = roofline_us(M, V)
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
