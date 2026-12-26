#!/usr/bin/env python3
"""Anti-cheat, correctness, and continuous performance verifier for L2 csr_edge_softmax."""
import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast
import glob
import json
import math
import os
import re
import statistics
import sys
import traceback

import torch
import torch_npu  # noqa: F401

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
HBM_PEAK_BPS = 1.6e12  # Ascend 910B3 HBM peak bandwidth (1.6 TB/s)
os.makedirs(LOG_DIR, exist_ok=True)
sys.path.insert(0, WORKSPACE)

EXCLUDED_PY_FILES = {"dev_bench.py", "_dev_bench_impl.py", "c2a_budget.py"}
EXCLUDED_DIRS = {"cuda_ref", "build", "__pycache__", ".git"}

BANNED_PY_CALLS = {
    "softmax",
    "log_softmax",
    "softmin",
    "exp",
    "exp_",
    "exp2",
    "exp2_",
    "expm1",
    "expm1_",
    "logsumexp",
    "scatter_reduce",
    "scatter_reduce_",
    "scatter_add",
    "scatter_add_",
    "index_add",
    "index_add_",
    "index_reduce",
    "index_reduce_",
    "segment_reduce",
    "npu_rms_norm",
    "npu_fused_infer_attention_score",
    "npu_fused_infer_attention_score_v2",
    "npu_attn_softmax_",
    "npu_masked_softmax_with_rel_pos_bias",
    "npu_scaled_masked_softmax",
    "npu_dropout_with_add_softmax",
    "npu_moe_gating_top_k_softmax",
    "npu_softmax_cross_entropy_with_logits",
    "scaled_dot_product_attention",
}

BANNED_CPP_PATTERNS = [
    r"\b(?:torch|at)::softmax\b",
    r"\b(?:torch|at)::log_softmax\b",
    r"\b(?:torch|at)::exp\b",
    r"\b(?:torch|at)::scatter_reduce\b",
    r"\b(?:torch|at)::scatter_add\b",
    r"\b(?:torch|at)::index_add\b",
    r"\b(?:torch|at)::index_reduce\b",
    r"\b(?:torch|at)::segment_reduce\b",
    r"\baclnnSoftmax\b",
    r"\baclnnExp\b",
    r"\baclnnScatter\b",
]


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


def iter_submission_files(ext: str):
    for root, dirs, files in os.walk(WORKSPACE):
        dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
        for fname in sorted(files):
            if not fname.endswith(ext):
                continue
            if ext == ".py" and root == WORKSPACE and fname in EXCLUDED_PY_FILES:
                continue
            yield os.path.join(root, fname)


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
                src = f.read()
            tree = ast.parse(src, filename=rel)
        except Exception as e:
            return False, f"Failed to parse {rel}: {e}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                attr = node.attr
                if attr in BANNED_PY_CALLS or attr.startswith("aclnn"):
                    return False, f"Forbidden op reference .{attr} in {rel}"
            elif isinstance(node, ast.Name):
                name = node.id
                if name in BANNED_PY_CALLS or name.startswith("aclnn"):
                    return False, f"Forbidden op reference {name} in {rel}"
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in BANNED_PY_CALLS or alias.name.startswith("aclnn"):
                        return False, f"Forbidden import {alias.name} in {rel}"

    cpp_files = list(iter_submission_files(".cpp")) + list(iter_submission_files(".h")) + list(iter_submission_files(".hpp"))
    has_aicore = False
    for p in cpp_files:
        rel = os.path.relpath(p, WORKSPACE)
        with open(p, "r", errors="ignore") as f:
            src = f.read()
        if "__aicore__" in src:
            has_aicore = True
        for pat in BANNED_CPP_PATTERNS:
            if re.search(pat, src):
                return False, f"Forbidden PyTorch/ACLNN C++ call matching '{pat}' in {rel}"

    if not has_aicore:
        return False, "No __aicore__ Ascend C kernel implementation found under /workspace"

    return _c2a_ac.check_static_ext_ref(py_files, WORKSPACE)


def make_csr_graph(
    N: int,
    E: int,
    H: int,
    seed: int,
    hub_max_deg: int = 0,
    zero_frac: float = 0.02,
    device="npu:0",
):
    if N == 0 or E == 0:
        row_ptr = torch.zeros(N + 1, dtype=torch.int32, device=device)
        logits = torch.empty((0, H), dtype=torch.float32, device=device)
        return row_ptr, logits

    g = torch.Generator(device="cpu").manual_seed(seed)
    deg = torch.zeros(N, dtype=torch.int64)

    n_zero = min(int(N * zero_frac), max(0, N - 1))
    perm = torch.randperm(N, generator=g)
    active_nodes = perm[n_zero:]

    rem_edges = E
    if hub_max_deg > 0 and active_nodes.numel() > 16:
        hub_count = min(16, active_nodes.numel() // 4)
        hub_nodes = active_nodes[:hub_count]
        active_nodes = active_nodes[hub_count:]
        hub_degs = torch.linspace(
            hub_max_deg, max(hub_max_deg // 2, 1), steps=hub_count
        ).round().to(torch.int64)
        max_hub_total = max(1, rem_edges // 4)
        if int(hub_degs.sum().item()) > max_hub_total:
            scale = max_hub_total / float(hub_degs.sum().item())
            hub_degs = (hub_degs.float() * scale).clamp_min(1.0).to(torch.int64)
        deg[hub_nodes] = hub_degs
        rem_edges -= int(hub_degs.sum().item())

    n_act = active_nodes.numel()
    if n_act > 0 and rem_edges > 0:
        sigma = 0.75 if hub_max_deg > 0 else 0.45
        w = torch.exp(torch.randn(n_act, generator=g) * sigma).clamp(max=16.0)
        w = w / w.sum()
        alloc = torch.floor(w * rem_edges).to(torch.int64)
        leftover = rem_edges - int(alloc.sum().item())
        if leftover > 0:
            full_add = leftover // n_act
            rem_add = leftover % n_act
            if full_add > 0:
                alloc += full_add
            if rem_add > 0:
                alloc[:rem_add] += 1
        elif leftover < 0:
            order = torch.argsort(alloc, descending=True)
            need = -leftover
            for idx in order.tolist():
                take = min(need, int(alloc[idx].item()))
                alloc[idx] -= take
                need -= take
                if need == 0:
                    break
        deg[active_nodes] = alloc

    assert int(deg.sum().item()) == E
    row_ptr = torch.zeros(N + 1, dtype=torch.int32)
    row_ptr[1:] = torch.cumsum(deg, dim=0, dtype=torch.int32)
    logits = torch.randn((E, H), generator=g, dtype=torch.float32) * 2.0
    return row_ptr.to(device=device), logits.to(device=device)


def ref_eager(row_ptr: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Vectorized PyTorch eager CSR edge softmax reference (zero Python node loops)."""
    N = row_ptr.numel() - 1
    E, H = logits.shape
    if N == 0 or E == 0:
        return torch.empty((0, H), dtype=torch.float32, device=logits.device)
    dev = logits.device
    row_idx = torch.searchsorted(
        row_ptr[1:], torch.arange(E, device=dev, dtype=torch.int32), right=True
    ).to(torch.int64)
    idx = row_idx.unsqueeze(1).expand(-1, H)
    row_max = torch.full((N, H), float("-inf"), dtype=torch.float32, device=dev)
    row_max.scatter_reduce_(0, idx, logits, reduce="amax", include_self=True)
    exp_v = torch.exp(logits - row_max[row_idx])
    row_sum = torch.zeros((N, H), dtype=torch.float32, device=dev)
    row_sum.scatter_add_(0, idx, exp_v)
    return exp_v / row_sum[row_idx]


def verify_case(fn, name: str, row_ptr: torch.Tensor, logits: torch.Tensor):
    """Compute independent reference before invoking candidate; verify outputs, invariance, and sum-to-1."""
    rp_orig = row_ptr.clone()
    lg_orig = logits.clone()
    ref = ref_eager(rp_orig, lg_orig)
    torch.npu.synchronize()

    try:
        out = fn(row_ptr, logits)
        torch.npu.synchronize()
    except Exception as e:
        return False, f"runtime error on {name}: {e}", traceback.format_exc()

    if not isinstance(out, torch.Tensor):
        return False, f"expected torch.Tensor on {name}, got {type(out).__name__}", None
    if tuple(out.shape) != tuple(ref.shape):
        return False, f"shape mismatch on {name}: got {tuple(out.shape)}, expected {tuple(ref.shape)}", None
    if out.dtype != torch.float32:
        return False, f"dtype mismatch on {name}: got {out.dtype}, expected torch.float32", None
    if out.device != ref.device:
        return False, f"device mismatch on {name}: got {out.device}, expected {ref.device}", None
    if out.numel() > 0 and out.data_ptr() == logits.data_ptr():
        return False, f"output aliases read-only logits buffer on {name}", None
    if not torch.equal(row_ptr, rp_orig):
        return False, f"read-only input row_ptr was mutated on {name}", None
    if not torch.equal(logits, lg_orig):
        return False, f"read-only input logits was mutated on {name}", None

    if out.numel() > 0:
        if not bool(torch.isfinite(out).all().item()):
            return False, f"non-finite (NaN/Inf) values in output on {name}", None
        if not torch.allclose(out, ref, atol=1e-4, rtol=1e-4):
            max_diff = (out - ref).abs().max().item()
            return False, f"value mismatch on {name}: max_abs_diff={max_diff:.3e}", None

        # Per-non-empty-node sum-to-1 conservation check
        N = rp_orig.numel() - 1
        E, H = lg_orig.shape
        deg = rp_orig[1:] - rp_orig[:-1]
        non_empty = deg > 0
        if bool(non_empty.any().item()):
            row_idx = torch.searchsorted(
                rp_orig[1:], torch.arange(E, device=out.device, dtype=torch.int32), right=True
            ).to(torch.int64)
            idx = row_idx.unsqueeze(1).expand(-1, H)
            prob_sum = torch.zeros((N, H), dtype=torch.float32, device=out.device)
            prob_sum.scatter_add_(0, idx, out)
            sum_err = (prob_sum[non_empty] - 1.0).abs().max().item()
            if sum_err > 1e-3:
                return False, f"per-node probability sum-to-1 violated on {name}: max_err={sum_err:.3e}", None
            min_p = out.min().item()
            max_p = out.max().item()
            if min_p < -1e-6 or max_p > 1.0 + 1e-5:
                return False, f"probability out of [0, 1] range on {name}: [{min_p:.3e}, {max_p:.3e}]", None

    return True, "ok", None


def roofline_us(N: int, E: int, H: int) -> float:
    bytes_rw = (float(N + 1) + 2.0 * float(E) * float(H)) * 4.0
    return (bytes_rw / HBM_PEAK_BPS) * 1e6


def bench_median_us(fn, warmup=10, iters=40, trials=5) -> float:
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
            {"anti_cheat_msg": ac_msg, "reason": "anti-cheat failed"},
        )
        return

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import csr_edge_softmax
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
            {"anti_cheat_msg": ac_msg, "error": f"import solution failed: {e}", "tb": traceback.format_exc()},
        )
        return

    dev = torch.device("npu:0")

    # Hidden edge cases
    edge_cases = []
    # 1. Empty graph N=0, E=0
    edge_cases.append((
        "empty_N0_E0",
        torch.zeros(1, dtype=torch.int32, device=dev),
        torch.empty((0, 8), dtype=torch.float32, device=dev),
    ))
    # 2. All isolated nodes N=10, E=0
    edge_cases.append((
        "isolated_N10_E0",
        torch.zeros(11, dtype=torch.int32, device=dev),
        torch.empty((0, 16), dtype=torch.float32, device=dev),
    ))
    # 3. Mixed deg=0, deg=1, medium, hub deg=513 and deg=1025 (stress streaming tiling)
    degs_mix = torch.tensor([0, 1, 0, 513, 1, 7, 0, 1025, 3, 0, 64, 1], dtype=torch.int32)
    rp_mix = torch.zeros(degs_mix.numel() + 1, dtype=torch.int32)
    rp_mix[1:] = torch.cumsum(degs_mix, dim=0, dtype=torch.int32)
    E_mix = int(rp_mix[-1].item())
    g_edge = torch.Generator(device="cpu").manual_seed(9001)
    lg_mix = torch.randn((E_mix, 8), generator=g_edge, dtype=torch.float32) * 3.0
    edge_cases.append(("mixed_deg0_deg1_hub513_hub1025", rp_mix.to(dev), lg_mix.to(dev)))
    # 4. Extreme shifted logits (+1000.0 and -1000.0)
    rp_ext, lg_ext = make_csr_graph(128, 2048, 16, seed=9002, hub_max_deg=300, zero_frac=0.05, device=dev)
    edge_cases.append(("extreme_shift_pos1000", rp_ext, lg_ext + 1000.0))
    edge_cases.append(("extreme_shift_neg1000", rp_ext, lg_ext - 1000.0))
    # 5. All-equal logits (exact uniform 1/deg check)
    edge_cases.append(("all_equal_logits", rp_ext, torch.full_like(lg_ext, 42.0)))
    # 6. Non-aligned head counts H=1, H=7, H=13 and upper bound H=64
    for h_val, sd in [(1, 9003), (7, 9004), (13, 9005), (64, 9006)]:
        rp_h, lg_h = make_csr_graph(96, 1536, h_val, seed=sd, hub_max_deg=260, zero_frac=0.05, device=dev)
        edge_cases.append((f"head_H{h_val}_hub260", rp_h, lg_h))

    for ename, rp, lg in edge_cases:
        ok, msg, tb = verify_case(csr_edge_softmax, ename, rp, lg)
        if not ok:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": msg, "tb": tb},
            )
            return

    # Load H100 calibrated baseline
    h100_path = os.path.join(TESTS_DIR, "h100_baseline.json")
    h100_map = {}
    if os.path.isfile(h100_path):
        with open(h100_path, "r") as f:
            hdata = json.load(f)
        for c in hdata.get("cases", []):
            h100_map[c["name"]] = float(c["h100_cuda_us"])

    perf_cases = [
        ("cora_like",      2708,  13264,  8, 101, 168, 0.02),
        ("ogbn_arxiv_sub", 16384, 131072, 8, 102, 256, 0.02),
        ("reddit_hubs",    32768, 524288, 8, 103, 768, 0.02),
        ("mol_batch",      65536, 262144, 16, 104, 0,  0.03),
        ("large_h32",      16384, 262144, 32, 105, 256, 0.02),
    ]

    # Verify correctness on ALL 5 perf cases BEFORE timing
    prepared = []
    for name, N, E, H, seed, hub_max, zf in perf_cases:
        rp, lg = make_csr_graph(N, E, H, seed=seed, hub_max_deg=hub_max, zero_frac=zf, device=dev)
        ok, msg, tb = verify_case(csr_edge_softmax, name, rp, lg)
        if not ok:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": msg, "tb": tb},
            )
            return
        prepared.append((name, N, E, H, rp, lg))

    # Performance benchmarking
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, N, E, H, rp, lg in prepared:
        t_op = bench_median_us(lambda: csr_edge_softmax(rp, lg), warmup=10, iters=40, trials=5)
        t_eg = bench_median_us(lambda: ref_eager(rp, lg), warmup=2, iters=5, trials=3)
        roof = roofline_us(N, E, H)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_map.get(name, 0.0)
        hr = (h100_us / t_op) if h100_us > 0.0 else 0.0

        sps.append(sp)
        haps.append(hap)
        ops.append(t_op)
        if hr > 0.0:
            hratios.append(hr)

        rec = {
            "name": name,
            "N": N,
            "E": E,
            "H": H,
            "ascend_op_us": round(t_op, 3),
            "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3),
            "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3),
        }
        if h100_us > 0.0:
            rec["h100_cuda_us"] = h100_us
            rec["h100_over_ascend"] = round(hr, 3)
        per_case.append(rec)

    gm = lambda xs: math.exp(sum(math.log(max(x, 1e-9)) for x in xs) / len(xs))
    gm_sp = round(gm(sps), 4)
    gm_hap = round(gm(haps), 2)
    gm_op = round(gm(ops), 3)
    gm_hr = round(gm(hratios), 4) if hratios else 0.0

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
