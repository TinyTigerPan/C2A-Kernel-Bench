#!/usr/bin/env python3
"""Anti-cheat, correctness (out + state), speedup, and Roofline HAP verifier for L4 gdn_decode_16bit."""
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

FORBIDDEN_ATTRS = {
    "bmm", "matmul", "mm", "sigmoid", "sigmoid_", "softplus", "silu",
    "exp", "exp_", "rsqrt", "rsqrt_", "sqrt", "sqrt_", "npu_rms_norm",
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


def ref_gdn_mtp(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                num_accepted_tokens, state, output_gate, norm_weight,
                H, HV, scale, norm_eps, use_sigmoid_gate):
    D = 128
    ratio = HV // H
    num_req, width = state_indices.shape
    total_tokens = mixed_qkv.shape[0]
    out = torch.zeros(total_tokens, HV, D, device=mixed_qkv.device, dtype=torch.bfloat16)
    state_out = state.clone()

    for r in range(num_req):
        bos = int(cu_seqlens[r].item())
        eos = int(cu_seqlens[r + 1].item())
        ntok = eos - bos
        if ntok <= 0:
            continue
        acc = int(num_accepted_tokens[r].item())
        src_slot = int(state_indices[r, acc - 1].item()) if (0 < acc <= width) else 0
        if src_slot <= 0 or ntok > width:
            continue

        S = state_out[src_slot].float()
        for t in range(ntok):
            tok = bos + t
            row = mixed_qkv[tok].float()
            q = row[:H * D].view(H, D)
            k = row[H * D:2 * H * D].view(H, D)
            v = row[2 * H * D:2 * H * D + HV * D].view(HV, D)
            q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * scale
            k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
            q = q.repeat_interleave(ratio, dim=0)
            k = k.repeat_interleave(ratio, dim=0)

            a_val = a[tok].float()
            b_val = b[tok].float()
            g = -torch.exp(a_log.float()) * F.softplus(a_val + dt_bias.float())
            decay = torch.exp(g).view(HV, 1, 1)
            beta = torch.sigmoid(b_val).view(HV, 1)

            S = S * decay
            v_pred = torch.bmm(S, k.unsqueeze(-1)).squeeze(-1)
            delta = (v - v_pred) * beta
            S = S + delta.unsqueeze(-1) * k.unsqueeze(-2)
            o_raw = torch.bmm(S, q.unsqueeze(-1)).squeeze(-1).to(torch.bfloat16).float()

            dst_slot = int(state_indices[r, t].item())
            if dst_slot > 0:
                state_out[dst_slot] = S.to(state.dtype)

            rstd = torch.rsqrt((o_raw * o_raw).mean(dim=-1, keepdim=True) + norm_eps)
            gate_in = output_gate[tok].float().view(HV, D)
            gate = torch.sigmoid(gate_in) if use_sigmoid_gate else F.silu(gate_in)
            out[tok] = (o_raw * rstd * norm_weight.float().unsqueeze(0) * gate).to(torch.bfloat16)
    return out, state_out



def ref_gdn_mtp_batched(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                        num_accepted_tokens, state_buf, output_gate, norm_weight,
                        H, HV, scale, norm_eps, use_sigmoid_gate):
    """Vectorized PyTorch eager baseline across batch B and heads HV (T-step recurrence only)."""
    D = 128
    ratio = HV // H
    B, T = state_indices.shape
    dev = mixed_qkv.device
    req_idx = torch.arange(B, device=dev, dtype=torch.long)
    src_slots = state_indices[req_idx, (num_accepted_tokens.long() - 1).clamp(0, T - 1)].long()
    S_flat = state_buf[src_slots].float().reshape(B * HV, D, D)

    row = mixed_qkv.float().view(B, T, -1)
    q_all = row[:, :, :H * D].view(B, T, H, D)
    k_all = row[:, :, H * D:2 * H * D].view(B, T, H, D)
    v_all = row[:, :, 2 * H * D:2 * H * D + HV * D].view(B, T, HV, D)
    q_all = (q_all * torch.rsqrt((q_all * q_all).sum(dim=-1, keepdim=True) + 1e-6) * scale).repeat_interleave(ratio, dim=2)
    k_all = (k_all * torch.rsqrt((k_all * k_all).sum(dim=-1, keepdim=True) + 1e-6)).repeat_interleave(ratio, dim=2)

    g_all = -torch.exp(a_log.float()).view(1, 1, HV) * F.softplus(
        a.float().view(B, T, HV) + dt_bias.float().view(1, 1, HV)
    )
    decay_all = torch.exp(g_all)
    beta_all = torch.sigmoid(b.float().view(B, T, HV))

    o_raw_steps = []
    for t in range(T):
        k_t = k_all[:, t].reshape(B * HV, D, 1)
        q_t = q_all[:, t].reshape(B * HV, D, 1)
        v_t = v_all[:, t].reshape(B * HV, D)
        dec_t = decay_all[:, t].reshape(B * HV, 1, 1)
        beta_t = beta_all[:, t].reshape(B * HV, 1)

        S_flat = S_flat * dec_t
        v_pred = torch.bmm(S_flat, k_t).squeeze(-1)
        delta = (v_t - v_pred) * beta_t
        S_flat = S_flat + delta.unsqueeze(-1) * k_t.transpose(-1, -2)
        o_t = torch.bmm(S_flat, q_t).squeeze(-1).to(torch.bfloat16).float()
        o_raw_steps.append(o_t.view(B, HV, D))

        dst_slots = state_indices[:, t].long()
        state_buf[dst_slots] = S_flat.view(B, HV, D, D).to(state_buf.dtype)

    o_raw = torch.stack(o_raw_steps, dim=1)
    rstd = torch.rsqrt((o_raw * o_raw).mean(dim=-1, keepdim=True) + norm_eps)
    gate_in = output_gate.float().view(B, T, HV, D)
    gate = torch.sigmoid(gate_in) if use_sigmoid_gate else F.silu(gate_in)
    out = (o_raw * rstd * norm_weight.float().view(1, 1, 1, D) * gate).to(torch.bfloat16).view(B * T, HV, D)
    return out, state_buf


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
        fn = solution.gdn_decode_16bit
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"import error: {e}"})
        return

    D = 128
    corr_configs = [
        ("varlen_invalid_slot_bf16_silu", [0, 1, 3, 5, 2], 8, 16, torch.bfloat16, torch.float32, torch.float32, False, True),
        ("spec_acc_fp16_state_sigmoid",   [4, 2, 4],       4, 16, torch.float16,  torch.bfloat16, torch.bfloat16, True, False),
        ("ratio1_dtfp16_long_mtp8",       [8, 7],          8, 8,  torch.bfloat16, torch.float16,  torch.float32, False, False),
    ]

    for name, lens, H, HV, state_dt, dtb_dt, nw_dt, sig_gate, inject_invalid in corr_configs:
        torch.manual_seed(777 + len(lens))
        B = len(lens)
        width = max(max(lens), 1)
        cu = [0]
        for l in lens:
            cu.append(cu[-1] + l)
        total_tok = cu[-1]
        num_slots = B * width + 5

        mixed_qkv = torch.randn(total_tok, (2 * H + HV) * D, device="npu:0", dtype=torch.bfloat16) * 0.5
        a = torch.randn(total_tok, HV, device="npu:0", dtype=torch.bfloat16) * 0.5
        b = torch.randn(total_tok, HV, device="npu:0", dtype=torch.bfloat16) * 0.5
        a_log = torch.randn(HV, device="npu:0", dtype=torch.float32) * 0.2 - 2.0
        dt_bias = torch.randn(HV, device="npu:0", dtype=dtb_dt) * 0.2
        state_indices = torch.arange(1, B * width + 1, device="npu:0", dtype=torch.int32).view(B, width)
        num_accepted = torch.ones(B, device="npu:0", dtype=torch.int32)
        if B >= 3 and width >= 2:
            num_accepted[0] = 2
        if inject_invalid and B >= 4:
            state_indices[1, 0] = 0
            state_indices[3, 1] = -1
        cu_seqlens = torch.tensor(cu, device="npu:0", dtype=torch.int32)
        state_init = torch.randn(num_slots, HV, D, D, device="npu:0", dtype=state_dt) * 0.1
        output_gate = torch.randn(total_tok, HV * D, device="npu:0", dtype=torch.bfloat16) * 0.5
        norm_weight = torch.randn(D, device="npu:0", dtype=nw_dt) * 0.5 + 1.0

        ref_out, ref_st = ref_gdn_mtp(
            mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
            num_accepted, state_init, output_gate, norm_weight,
            H, HV, D ** -0.5, 1e-6, sig_gate
        )
        st_run = state_init.clone()
        out_run = torch.full((total_tok, HV, D), float("nan"), device="npu:0", dtype=torch.bfloat16)
        try:
            fn(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
               num_accepted, st_run, output_gate, norm_weight, out_run,
               H, HV, D ** -0.5, 1e-6, sig_gate)
            torch.npu.synchronize()
        except Exception as e:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"runtime error on {name}: {e}", "traceback": traceback.format_exc()})
            return

        if tuple(out_run.shape) != (total_tok, HV, D) or out_run.dtype != torch.bfloat16 or out_run.device != mixed_qkv.device:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"out metadata mismatch on {name}"})
            return
        if tuple(st_run.shape) != tuple(state_init.shape) or st_run.dtype != state_dt or st_run.device != state_init.device:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"state metadata mismatch on {name}"})
            return
        if not torch.isfinite(out_run).all().item() or not torch.isfinite(st_run).all().item():
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"NaN/Inf in out or state on {name}"})
            return
        od = (out_run.float() - ref_out.float()).abs().max().item()
        sd = (st_run.float() - ref_st.float()).abs().max().item()
        if not (torch.allclose(out_run.float(), ref_out.float(), atol=3e-2, rtol=3e-2) and torch.allclose(st_run.float(), ref_st.float(), atol=2e-2, rtol=2e-2)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"accuracy failed on {name}: out_diff={od} state_diff={sd}"})
            return

    h100_map = {}
    if os.path.isfile("/tests/h100_baseline.json"):
        with open("/tests/h100_baseline.json") as f:
            for item in json.load(f).get("cases", []):
                h100_map[item["name"]] = item["h100_cuda_us"]

    perf_cases = [
        ("decode_b16_t1_h16_hv32_bf16", 16, 1, 16, 32, torch.bfloat16, False),
        ("mtp_b16_t4_h16_hv32_bf16",    16, 4, 16, 32, torch.bfloat16, False),
        ("mtp_b32_t4_h8_hv32_bf16",     32, 4, 8,  32, torch.bfloat16, True),
        ("mtp_b64_t2_h16_hv32_fp16",    64, 2, 16, 32, torch.float16,  False),
        ("mtp_b8_t8_h16_hv32_bf16",     8,  8, 16, 32, torch.bfloat16, False),
    ]

    per_case, speedups, haps, ascend_us, h100_ratios = [], [], [], [], []
    for name, B, T, H, HV, sdt, sg in perf_cases:
        torch.manual_seed(42)
        total_tok = B * T
        num_slots = B * T + 2
        mixed_qkv = torch.randn(total_tok, (2 * H + HV) * D, device="npu:0", dtype=torch.bfloat16) * 0.5
        a = torch.randn(total_tok, HV, device="npu:0", dtype=torch.bfloat16) * 0.5
        b = torch.randn(total_tok, HV, device="npu:0", dtype=torch.bfloat16) * 0.5
        a_log = torch.randn(HV, device="npu:0", dtype=torch.float32) * 0.2 - 2.0
        dt_bias = torch.randn(HV, device="npu:0", dtype=torch.float32) * 0.2
        state_indices = torch.arange(1, B * T + 1, device="npu:0", dtype=torch.int32).view(B, T)
        cu_seqlens = torch.arange(0, B * T + 1, T, device="npu:0", dtype=torch.int32)
        num_accepted = torch.ones(B, device="npu:0", dtype=torch.int32)
        state_init = torch.randn(num_slots, HV, D, D, device="npu:0", dtype=sdt) * 0.1
        output_gate = torch.randn(total_tok, HV * D, device="npu:0", dtype=torch.bfloat16) * 0.5
        norm_weight = torch.randn(D, device="npu:0", dtype=torch.float32) * 0.5 + 1.0

        # Verify correctness on EVERY perf case (HV=32) from independent cloned initial state before timing
        ref_out_p, ref_st_p = ref_gdn_mtp_batched(
            mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
            num_accepted, state_init.clone(), output_gate, norm_weight,
            H, HV, D ** -0.5, 1e-6, sg
        )
        st_check = state_init.clone()
        out_check = torch.full((total_tok, HV, D), float("nan"), device="npu:0", dtype=torch.bfloat16)
        try:
            fn(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
               num_accepted, st_check, output_gate, norm_weight, out_check,
               H, HV, D ** -0.5, 1e-6, sg)
            torch.npu.synchronize()
        except Exception as e:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"runtime error on perf case {name}: {e}", "traceback": traceback.format_exc()})
            return
        if tuple(out_check.shape) != (total_tok, HV, D) or out_check.dtype != torch.bfloat16 or out_check.device != mixed_qkv.device:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"out metadata mismatch on perf case {name}"})
            return
        if tuple(st_check.shape) != tuple(state_init.shape) or st_check.dtype != sdt or st_check.device != state_init.device:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"state metadata mismatch on perf case {name}"})
            return
        if not torch.isfinite(out_check).all().item() or not torch.isfinite(st_check).all().item():
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"NaN/Inf in out or state on perf case {name}"})
            return
        od_p = (out_check.float() - ref_out_p.float()).abs().max().item()
        sd_p = (st_check.float() - ref_st_p.float()).abs().max().item()
        if not (torch.allclose(out_check.float(), ref_out_p.float(), atol=3e-2, rtol=3e-2) and torch.allclose(st_check.float(), ref_st_p.float(), atol=2e-2, rtol=2e-2)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": True, "reason": f"accuracy failed on perf case {name}: out_diff={od_p} state_diff={sd_p}"})
            return

        state_op = state_init.clone()
        state_eg = state_init.clone()
        out = torch.empty(total_tok, HV, D, device="npu:0", dtype=torch.bfloat16)

        t_op = bench_median_us(
            lambda: fn(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                       num_accepted, state_op, output_gate, norm_weight, out,
                       H, HV, D ** -0.5, 1e-6, sg),
            warmup=3, iters=10, trials=3
        )
        t_eager = bench_median_us(
            lambda: ref_gdn_mtp_batched(mixed_qkv, a, b, a_log, dt_bias, state_indices, cu_seqlens,
                                        num_accepted, state_eg, output_gate, norm_weight,
                                        H, HV, D ** -0.5, 1e-6, sg),
            warmup=3, iters=10, trials=3
        )
        min_bytes = B * HV * D * D * 2 * (1 + T)
        t_roof = (min_bytes / PEAK_HBM_BPS) * 1e6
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
