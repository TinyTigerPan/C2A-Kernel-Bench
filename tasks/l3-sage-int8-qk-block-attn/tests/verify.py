import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
INT8_CUBE_PEAK_OPS = 626.0e12
BF16_CUBE_PEAK_FLOPS = 313.0e12
VEC_PEAK_FLOPS = 19.6e12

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
    banned = {"bmm", "einsum", "exp", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "round", "scaled_dot_product_attention", "softmax"}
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

def make_inputs(B, H, S, D, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    k = (torch.randn(B, H, S, D, generator=g) * 0.5 + 1.5).to(dev, torch.bfloat16).contiguous()
    v = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    return q, k, v, D ** -0.5

def ref_eager(q, k, v, sm_scale):
    B, H, S, D = q.shape
    NB = S // 64
    qf, kf, vf = q.float(), k.float(), v.float()
    k_sm = kf - kf.mean(dim=-2, keepdim=True)
    qb = qf.view(B, H, NB, 64, D)
    kb = k_sm.view(B, H, NB, 64, D)
    sq = qb.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-7) / 127.0
    sk = kb.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1e-7) / 127.0
    qi = torch.round(qb / sq).clamp(-127, 127).to(torch.int8)
    ki = torch.round(kb / sk).clamp(-127, 127).to(torch.int8)
    # exact integer dot product in fp32 (max magnitude 127*127*128 = 2.06e6 < 2^24)
    s_i32 = torch.matmul(qi.view(B, H, S, D).float(), ki.view(B, H, S, D).float().transpose(-1, -2))
    sq_e = sq.squeeze(-1).repeat_interleave(64, dim=-2).squeeze(-1)
    sk_e = sk.squeeze(-1).repeat_interleave(64, dim=-2).squeeze(-1)
    scores = s_i32 * (sm_scale * sq_e.unsqueeze(-1) * sk_e.unsqueeze(-2))
    p = torch.softmax(scores, dim=-1)
    return torch.matmul(p, vf).to(torch.bfloat16)

def roofline_us(B, H, S, D):
    bytes_rw = 4.0 * B * H * S * D * 2.0
    int8_ops = 2.0 * B * H * S * S * D
    bf16_ops = 2.0 * B * H * S * S * D
    vec_ops = 8.0 * B * H * S * S + 8.0 * B * H * S * D
    cube_s = int8_ops / INT8_CUBE_PEAK_OPS + bf16_ops / BF16_CUBE_PEAK_FLOPS
    return max(bytes_rw / HBM_PEAK_BPS, cube_s, vec_ops / VEC_PEAK_FLOPS) * 1e6

def check_output(out, ref, max_tol=2e-2, mean_tol=2e-3):
    if not isinstance(out, torch.Tensor):
        return False, {"error": f"expected Tensor, got {type(out).__name__}"}
    if out.shape != ref.shape:
        return False, {"error": f"shape mismatch {tuple(out.shape)} != {tuple(ref.shape)}"}
    if out.dtype != torch.bfloat16:
        return False, {"error": f"dtype mismatch {out.dtype} != torch.bfloat16"}
    if out.device != ref.device:
        return False, {"error": f"device mismatch {out.device} != {ref.device}"}
    if not torch.isfinite(out).all().item():
        return False, {"error": "non-finite values detected in output"}
    diff = (out.float() - ref.float()).abs()
    mx, me = diff.max().item(), diff.mean().item()
    if mx > max_tol or me > mean_tol:
        return False, {"max": mx, "mean": me}
    return True, {"max": mx, "mean": me}

def make_outlier_q_case(dev):
    # High-contrast Q outlier + block dynamic range + Smooth-K DC offset + non-default sm_scale.
    # Block 0 has outlier 127.0 (scale=1.0 -> 0.25 quantizes to 0); Block 1 has amax=0.25 (preserved as 127).
    # Plain unquantized FP32 attention and per-tensor INT8 both fail with max_diff ~ 3.0.
    B, H, S, D = 1, 2, 128, 64
    q = torch.full((B, H, S, D), 0.25, dtype=torch.bfloat16, device=dev)
    q[:, :, 0, 0] = 127.0
    k = torch.empty((B, H, S, D), dtype=torch.bfloat16, device=dev)
    k[:, :, :64, :] = 20.0
    k[:, :, 64:, :] = 12.0
    v = torch.empty((B, H, S, D), dtype=torch.bfloat16, device=dev)
    v[:, :, :64, :] = 3.0
    v[:, :, 64:, :] = -3.0
    return q.contiguous(), k.contiguous(), v.contiguous(), 0.25

def make_outlier_k_case(dev):
    # High-contrast K block outlier + block dynamic range + D=128 + non-default sm_scale.
    # Exact zero channel mean across K; Block 0 outlier 127.0 crushes +/-0.25 to 0 while Block 1 preserves +/-0.25.
    B, H, S, D = 1, 1, 128, 128
    q = torch.ones((B, H, S, D), dtype=torch.bfloat16, device=dev)
    q[:, :, :, 0] = 0.0
    k = torch.zeros((B, H, S, D), dtype=torch.bfloat16, device=dev)
    k[:, :, 0, 0] = 127.0
    k[:, :, 1, 0] = -127.0
    k[:, :, 2:33, 1:] = 0.25
    k[:, :, 33:64, 1:] = -0.25
    k[:, :, 64:96, 1:] = 0.25
    k[:, :, 96:128, 1:] = -0.25
    v = torch.empty((B, H, S, D), dtype=torch.bfloat16, device=dev)
    v[:, :, :33, :] = 4.0
    v[:, :, 33:64, :] = -4.0
    v[:, :, 64:96, :] = 1.0
    v[:, :, 96:128, :] = -1.0
    return q.contiguous(), k.contiguous(), v.contiguous(), 0.25

def bench_us(fn, warmup=3, iters=10):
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
        from solution import sage_int8_qk_block_attn
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: single block S=64
    q1, k1, v1, sc1 = make_inputs(1, 2, 64, 64, dev, seed=77)
    r1 = ref_eager(q1, k1, v1, sc1)
    o1 = sage_int8_qk_block_attn(q1, k1, v1, sc1)
    torch.npu.synchronize()
    ok1, info1 = check_output(o1, r1)
    if not ok1:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "single_block_s64", **info1,
        })
        return

    # Edge 2: constant K (k_sm == 0 -> scale clamp 1e-7)
    q2, k2, v2, sc2 = make_inputs(1, 1, 128, 128, dev, seed=88)
    k2.fill_(2.5)
    r2 = ref_eager(q2, k2, v2, sc2)
    o2 = sage_int8_qk_block_attn(q2, k2, v2, sc2)
    torch.npu.synchronize()
    ok2, info2 = check_output(o2, r2)
    if not ok2:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "constant_k", **info2,
        })
        return

    # Edge 3 & 4: high-contrast Q/K outliers + block dynamic range + non-default sm_scale
    for ename, maker in [
        ("outlier_q_block_dynamic_range", make_outlier_q_case),
        ("outlier_k_block_dynamic_range", make_outlier_k_case),
    ]:
        qe, ke, ve, sce = maker(dev)
        re = ref_eager(qe, ke, ve, sce)
        oe = sage_int8_qk_block_attn(qe, ke, ve, sce)
        torch.npu.synchronize()
        oke, infoe = check_output(oe, re)
        if not oke:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, **infoe,
            })
            return

    cases = [
        ("dit_b1_h8_s256_d64",   1,  8,  256,  64),
        ("dit_b1_h8_s512_d128",  1,  8,  512, 128),
        ("dit_b2_h8_s1024_d64",  2,  8, 1024,  64),
        ("dit_b1_h16_s1024_d128",1, 16, 1024, 128),
        ("dit_b1_h8_s2048_d128", 1,  8, 2048, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, B, H, S, D in cases:
        q, k, v, sc = make_inputs(B, H, S, D, dev, seed=42)
        ref = ref_eager(q, k, v, sc)
        out = sage_int8_qk_block_attn(q, k, v, sc)
        torch.npu.synchronize()
        ok, info = check_output(out, ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, **info,
            })
            return
        t_op = bench_us(lambda: sage_int8_qk_block_attn(q, k, v, sc), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(q, k, v, sc), warmup=2, iters=6)
        roof = roofline_us(B, H, S, D)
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
    gm_sp, gm_hap, gm_op, gm_hr = round(gm(sps), 4), round(gm(haps), 2), round(gm(ops), 3), round(gm(hratios), 4)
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
