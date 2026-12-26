import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12

def write_result(reward_num: dict, details: dict):
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(reward_num, f, indent=2)
    with open("/logs/verifier/details.json", "w") as f:
        json.dump(details, f, indent=2)

def check_anti_cheat():
    import _c2a_anticheat as _c2a_ac
    sol_path = "/workspace/solution.py"
    if not os.path.exists(sol_path):
        return False, "solution.py missing"
    py_files = _c2a_ac.collect_imported_py(sol_path, "/workspace")
    banned = {"argsort", "cumsum", "exp", "log_softmax", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax", "sort", "topk"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

def ref_fsm(logits, bitmask, top_p, temperature):
    B, V = logits.shape
    dev = logits.device
    shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32)
    bm_exp = bitmask.unsqueeze(-1).expand(B, bitmask.shape[1], 32).contiguous()
    sh_exp = shifts.expand_as(bm_exp).contiguous()
    bits = (torch.bitwise_right_shift(bm_exp, sh_exp) & 1).reshape(B, -1)[:, :V].bool()
    scaled = torch.where(bits, logits / temperature, torch.full_like(logits, float("-inf")))
    any_ok = bits.any(dim=-1, keepdim=True)
    safe = torch.where(any_ok, scaled, torch.zeros_like(scaled))
    p = torch.softmax(safe, dim=-1)
    p = torch.where(bits, p, torch.zeros_like(p))
    sorted_p, _ = torch.sort(p, dim=-1, descending=True)
    cs = torch.cumsum(sorted_p, dim=-1)
    hit = cs >= top_p
    k_idx = torch.where(hit.any(dim=-1), hit.int().argmax(dim=-1), torch.full((B,), V - 1, device=dev))
    tau = sorted_p.gather(-1, k_idx.unsqueeze(-1))
    kept = torch.where((p >= tau) & bits & (p > 0.0), p, torch.zeros_like(p))
    denom = kept.sum(dim=-1, keepdim=True)
    return torch.where(denom > 0.0, kept / denom.clamp(min=1e-30), torch.zeros_like(kept))

def roofline_us(B, V):
    bm_stride = (V + 31) // 32
    bytes_rw = (B * V * 2 + B * bm_stride) * 4
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=3, iters=12):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_probs(got, ref, bitmask):
    if got.shape != ref.shape or got.dtype != torch.float32:
        return False, f"shape/dtype mismatch {got.shape}/{got.dtype}"
    if not torch.isfinite(got).all():
        return False, "non-finite values in output"
    B, V = got.shape
    shifts = torch.arange(32, device=got.device, dtype=torch.int32).view(1, 1, 32)
    bm_exp = bitmask.unsqueeze(-1).expand(B, bitmask.shape[1], 32).contiguous()
    sh_exp = shifts.expand_as(bm_exp).contiguous()
    bits = (torch.bitwise_right_shift(bm_exp, sh_exp) & 1).reshape(B, -1)[:, :V].bool()
    forb_max = got[~bits].abs().max().item() if (~bits).any() else 0.0
    if forb_max > 0.0:
        return False, f"forbidden token leaked prob={forb_max:.3e}"
    err = (got - ref).abs().max().item()
    l1_err = (got - ref).abs().sum(dim=-1).max().item()
    if err > 2e-4 or l1_err > 1e-3:
        return False, f"max_err={err:.3e} l1_err={l1_err:.3e}"
    return True, f"max_err={err:.2e} l1={l1_err:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import fsm_bitmask_top_p_probs
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: all-zero bitmask, single allowed token, uniform ties, non-multiple-of-32 V=500, top_p=1.0
    torch.manual_seed(888)
    B_e, V_e = 5, 500
    bm_s = (V_e + 31) // 32
    l_e = torch.randn(B_e, V_e, dtype=torch.float32, device=dev) * 2.0
    l_e[2, :] = 1.5  # uniform ties
    bm_e = torch.zeros((B_e, bm_s), dtype=torch.int32, device=dev)
    bm_e[0, :] = 0             # all forbidden -> all 0
    bm_e[1, 3] = 1 << 7        # single allowed token -> prob 1.0
    bm_e[2, :4] = -1           # uniform 128 tokens tied
    bm_e[3, :] = -1            # all allowed
    bm_e[4, 15] = 0x000FFFFF   # tail bits near V=500
    ref_e = ref_fsm(l_e, bm_e, 0.75, 0.9)
    got_e = fsm_bitmask_top_p_probs(l_e, bm_e, 0.75, 0.9)
    torch.npu.synchronize()
    ok_e, msg_e = check_probs(got_e, ref_e, bm_e)
    if not ok_e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": msg_e})
        return

    cases = [
        ("bitmask_b16_v32768_p090",   16,  32768, 0.90, 1.0),
        ("bitmask_b32_v65536_p095",   32,  65536, 0.95, 0.8),
        ("bitmask_b64_v131072_p090",  64, 131072, 0.90, 1.2),
        ("bitmask_b40_v131072_p095",  40, 131072, 0.95, 0.7),
        ("bitmask_b80_v65536_p080",   80,  65536, 0.80, 1.0),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for i, (name, B, V, top_p, temp) in enumerate(cases):
        torch.manual_seed(4300 + i)
        logits = torch.randn(B, V, dtype=torch.float32, device=dev) * 2.5
        bm_stride = (V + 31) // 32
        raw_mask = (torch.rand(B, bm_stride, 32, device=dev) < 0.20).to(torch.int32)
        shifts = torch.arange(32, device=dev, dtype=torch.int32).view(1, 1, 32).expand_as(raw_mask).contiguous()
        bitmask = torch.bitwise_left_shift(raw_mask, shifts).sum(dim=-1).to(torch.int32)

        ref = ref_fsm(logits, bitmask, top_p, temp)
        got = fsm_bitmask_top_p_probs(logits, bitmask, top_p, temp)
        torch.npu.synchronize()
        ok, info = check_probs(got, ref, bitmask)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": info})
            return

        t_op = bench_us(lambda: fsm_bitmask_top_p_probs(logits, bitmask, top_p, temp))
        t_eg = bench_us(lambda: ref_fsm(logits, bitmask, top_p, temp))
        roof = roofline_us(B, V)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "quality": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(h_ratio, 3),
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
    write_result({
        "reward": gm_sp, "correctness": 1.0, "anti_cheat_pass": 1.0,
        "geomean_speedup_vs_eager": gm_sp, "geomean_hap_pct": gm_hap,
        "ascend_geomean_us": gm_op, "geomean_h100_over_ascend": gm_hr,
    }, {"anti_cheat_msg": ac_msg, "per_case": per_case})

if __name__ == "__main__":
    main()
