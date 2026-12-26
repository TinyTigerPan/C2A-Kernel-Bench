import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time, traceback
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
    banned = {"index_put_", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "rms_norm", "rsqrt", "scaled_dot_product_attention", "scatter_"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.MatMult):
                return False, f"banned @ operator in {rel}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

def make_cos_sin(max_pos, dev):
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 32, device=dev, dtype=torch.float32) / 32.0))
    t_pos = torch.arange(max_pos, device=dev, dtype=torch.float32)
    freqs = torch.outer(t_pos, inv_freq)
    return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1).contiguous()

def ref_eager(q, kv, k_cache, slot_mapping, position_ids, cos_sin_cache, eps=1e-6, bs=64, apply_q_norm=True):
    qf = q.float()
    if apply_q_norm:
        qf = qf * torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
    cs = cos_sin_cache[position_ids]
    cos = cs[:, :32].unsqueeze(1)
    sin = cs[:, 32:].unsqueeze(1)
    qr = qf[:, :, 448:]
    qe = qr[..., 0::2].clone()
    qo = qr[..., 1::2].clone()
    qf[:, :, 448::2] = qe * cos - qo * sin
    qf[:, :, 449::2] = qe * sin + qo * cos
    q.copy_(qf.to(torch.bfloat16))

    n_ins = slot_mapping.size(0)
    if n_ins > 0:
        kvf = kv[:n_ins].float()
        c_kv = cs[:n_ins, :32]
        s_kv = cs[:n_ins, 32:]
        kr = kvf[:, 448:]
        ke = kr[:, 0::2].clone()
        ko = kr[:, 1::2].clone()
        kvf[:, 448::2] = ke * c_kv - ko * s_kv
        kvf[:, 449::2] = ke * s_kv + ko * c_kv
        kv_b = kvf.to(torch.bfloat16)
        valid = slot_mapping >= 0
        if valid.any():
            k_cache.view(-1, 512)[slot_mapping[valid]] = kv_b[valid]

def verify_case(fn, name, q0, kv, kc0, sm, pos, cs, eps, bs, qn, dev):
    # Clone read-only inputs and compute reference BEFORE invoking candidate
    kv_orig = kv.clone()
    sm_orig = sm.clone()
    pos_orig = pos.clone()
    cs_orig = cs.clone()

    q_ref, kc_ref = q0.clone(), kc0.clone()
    if q0.size(0) > 0:
        ref_eager(q_ref, kv_orig, kc_ref, sm_orig, pos_orig, cs_orig, eps, bs, qn)

    q_op, kc_op = q0.clone(), kc0.clone()
    q_ptr, kc_ptr = q_op.data_ptr(), kc_op.data_ptr()
    try:
        ret = fn(q_op, kv, kc_op, sm, pos, cs, eps, bs, qn)
        torch.npu.synchronize()
    except Exception as e:
        return False, {"failed_case": name, "error": str(e), "tb": traceback.format_exc()}, q_op, kc_op, q_ref, kc_ref

    if ret is not None:
        return False, {"failed_case": name, "reason": f"expected None return, got {type(ret).__name__}"}, q_op, kc_op, q_ref, kc_ref
    if tuple(q_op.shape) != tuple(q0.shape) or q_op.dtype != q0.dtype or q_op.device != dev:
        return False, {"failed_case": name, "reason": f"q shape/dtype/device mismatch: {tuple(q_op.shape)}/{q_op.dtype}/{q_op.device}"}, q_op, kc_op, q_ref, kc_ref
    if tuple(kc_op.shape) != tuple(kc0.shape) or kc_op.dtype != kc0.dtype or kc_op.device != dev:
        return False, {"failed_case": name, "reason": f"k_cache shape/dtype/device mismatch: {tuple(kc_op.shape)}/{kc_op.dtype}/{kc_op.device}"}, q_op, kc_op, q_ref, kc_ref
    if q_op.data_ptr() != q_ptr or kc_op.data_ptr() != kc_ptr:
        return False, {"failed_case": name, "reason": "in-place output storage pointer changed"}, q_op, kc_op, q_ref, kc_ref

    # Verify read-only inputs were not mutated
    if kv.numel() > 0 and not torch.equal(kv, kv_orig):
        return False, {"failed_case": name, "reason": "read-only input kv was mutated"}, q_op, kc_op, q_ref, kc_ref
    if sm.numel() > 0 and not torch.equal(sm, sm_orig):
        return False, {"failed_case": name, "reason": "read-only input slot_mapping was mutated"}, q_op, kc_op, q_ref, kc_ref
    if pos.numel() > 0 and not torch.equal(pos, pos_orig):
        return False, {"failed_case": name, "reason": "read-only input position_ids was mutated"}, q_op, kc_op, q_ref, kc_ref
    if not torch.equal(cs, cs_orig):
        return False, {"failed_case": name, "reason": "read-only input cos_sin_cache was mutated"}, q_op, kc_op, q_ref, kc_ref

    # Verify finiteness
    if q_op.numel() > 0 and not torch.isfinite(q_op).all().item():
        return False, {"failed_case": name, "reason": "non-finite (NaN/Inf) value in q"}, q_op, kc_op, q_ref, kc_ref
    if kc_op.numel() > 0 and not torch.isfinite(kc_op).all().item():
        return False, {"failed_case": name, "reason": "non-finite (NaN/Inf) value in k_cache"}, q_op, kc_op, q_ref, kc_ref

    # Verify untouched cache slots are bit-exact (including N == 0)
    total_slots = kc_op.size(0) * kc_op.size(1)
    touched = torch.zeros(total_slots, dtype=torch.bool, device=dev)
    if q0.size(0) > 0 and sm_orig.numel() > 0:
        valid = sm_orig >= 0
        if valid.any():
            touched[sm_orig[valid]] = True
    untouched = ~touched
    if untouched.any():
        if not torch.equal(kc_op.view(-1, 512)[untouched], kc_ref.view(-1, 512)[untouched]):
            return False, {"failed_case": name, "reason": "untouched k_cache slot was modified"}, q_op, kc_op, q_ref, kc_ref

    if q0.size(0) > 0:
        if not qn and not torch.equal(q_op[:, :, :448], q0[:, :, :448]):
            return False, {"failed_case": name, "reason": "unchanged q[:, :, :448] modified when apply_q_norm=False"}, q_op, kc_op, q_ref, kc_ref
        if not (torch.allclose(q_op.float(), q_ref.float(), atol=3.5e-2, rtol=3.5e-2)
                and torch.allclose(kc_op.float(), kc_ref.float(), atol=3.5e-2, rtol=3.5e-2)):
            return False, {
                "failed_case": name,
                "diff_q": float((q_op.float() - q_ref.float()).abs().max().item()),
                "diff_kc": float((kc_op.float() - kc_ref.float()).abs().max().item()),
            }, q_op, kc_op, q_ref, kc_ref

    return True, None, q_op, kc_op, q_ref, kc_ref

def roofline_us(N, N_valid, H, apply_q_norm):
    q_dim = 512 if apply_q_norm else 64
    q_bytes = 2.0 * N * H * q_dim * 2.0
    kv_bytes = 2.0 * N_valid * 512 * 2.0
    meta_bytes = N * (64 * 4.0 + 8.0) + N_valid * 8.0
    return ((q_bytes + kv_bytes + meta_bytes) / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=10, iters=30):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import deepseek_v4_qnorm_rope_kv
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cs = make_cos_sin(4096, dev)

    # Edge cases: N=0, N=1, DP-padded N_ins < N, negative slots (-1), apply_q_norm=False
    edge_specs = [
        ("edge_n0",         0,  0,  8,  32, True,  False),
        ("edge_n1_h8",      1,  1,  8,  32, True,  False),
        ("edge_dp_neg",     17, 11, 16, 16, True,  True),
        ("edge_no_qnorm",   33, 25, 16, 32, False, True),
    ]
    for ename, N, N_ins, H, bs, qn, has_neg in edge_specs:
        torch.manual_seed(101 + N + H)
        num_blocks = max(4, (N + bs - 1) // bs + 4)
        q0 = torch.randn(N, H, 512, dtype=torch.bfloat16, device=dev)
        kv = torch.randn(N, 512, dtype=torch.bfloat16, device=dev)
        kc0 = torch.randn(num_blocks, bs, 512, dtype=torch.bfloat16, device=dev) * 0.25
        sm = torch.randperm(num_blocks * bs, device=dev, dtype=torch.int64)[:N_ins]
        if has_neg and N_ins > 2:
            sm[0] = -1
            sm[-1] = -1
        pos = torch.randint(0, 4096, (N,), dtype=torch.int64, device=dev)

        ok, err, _, _, _, _ = verify_case(deepseek_v4_qnorm_rope_kv, ename, q0, kv, kc0, sm, pos, cs, 1e-6, bs, qn, dev)
        if not ok:
            err["anti_cheat_msg"] = ac_msg
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, err)
            return

    cases = [
        ("decode_16_H64_bs64_qnorm",         16,   16,   64,  64, True),
        ("decode_64_H128_bs64_qnorm",        64,   64,   128, 64, True),
        ("prefill_512_H128_bs64_qnorm",      512,  512,  128, 64, True),
        ("prefill_2048_H128_bs64_qnorm",     2048, 2048, 128, 64, True),
        ("prefill_1024_H64_bs32_dp_noqnorm", 1024, 896,  64,  32, False),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, N_ins, H, bs, qn) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        num_blocks = (N + bs - 1) // bs + 8
        q0 = torch.randn(N, H, 512, dtype=torch.bfloat16, device=dev)
        kv = torch.randn(N, 512, dtype=torch.bfloat16, device=dev)
        kc0 = torch.zeros(num_blocks, bs, 512, dtype=torch.bfloat16, device=dev)
        sm = torch.randperm(num_blocks * bs, device=dev, dtype=torch.int64)[:N_ins]
        if N_ins < N:
            sm[::16] = -1
        pos = torch.randint(0, 4096, (N,), dtype=torch.int64, device=dev)

        ok, err, q_op, kc_op, q_ref, kc_ref = verify_case(
            deepseek_v4_qnorm_rope_kv, name, q0, kv, kc0, sm, pos, cs, 1e-6, bs, qn, dev
        )
        if not ok:
            err["anti_cheat_msg"] = ac_msg
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, err)
            return

        t_op = bench_us(lambda: deepseek_v4_qnorm_rope_kv(q_op, kv, kc_op, sm, pos, cs, 1e-6, bs, qn), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(q_ref, kv, kc_ref, sm, pos, cs, 1e-6, bs, qn), warmup=5, iters=15)
        roof = roofline_us(N, int((sm >= 0).sum().item()), H, qn)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
