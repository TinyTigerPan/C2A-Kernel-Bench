import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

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
    banned = {"bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def ref_eager(q_nope, q_pe, ckv_cache, kpe_cache, page_table, seq_lens, sm_scale):
    B, H, Dc = q_nope.shape
    ps = ckv_cache.shape[1]
    out = torch.zeros(B, H, Dc, dtype=torch.bfloat16, device=q_nope.device)
    for b in range(B):
        L = int(seq_lens[b].item())
        if L <= 0:
            continue
        pos = torch.arange(L, device=q_nope.device)
        pages = page_table[b, pos // ps].long()
        offs = (pos % ps).long()
        c = ckv_cache[pages, offs].float()
        kp = kpe_cache[pages, offs].float()
        qn = q_nope[b].float()
        qp = q_pe[b].float()
        scores = (qn @ c.t() + qp @ kp.t()) * sm_scale
        probs = torch.softmax(scores, dim=-1)
        out[b] = (probs @ c).to(torch.bfloat16)
    return out

def roofline_us(B, H, seq_lens):
    tot_t = float(seq_lens.clamp(min=0).sum().item())
    bytes_rw = (B * H * (512 + 64 + 512) + tot_t * (512 + 64)) * 2.0
    flops = 2.0 * tot_t * H * (512 + 64 + 512)
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=2, iters=8):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_output(y_op, y_ref):
    if y_op.shape != y_ref.shape or y_op.dtype != torch.bfloat16:
        return False, f"shape/dtype mismatch: {y_op.shape} {y_op.dtype}"
    a, b = y_op.float(), y_ref.float()
    if not torch.isfinite(a).all():
        return False, "non-finite output"
    rel_l2 = ((a - b).norm() / b.norm().clamp_min(1e-8)).item()
    ok_close = torch.allclose(a, b, atol=1.5e-2, rtol=2.5e-2)
    if not (ok_close and rel_l2 <= 1.0e-2):
        return False, f"max_abs={(a-b).abs().max().item():.4e} rel_l2={rel_l2:.4e}"
    return True, f"rel_l2={rel_l2:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import mla_paged_decode_absorbed
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    sm_scale = 1.0 / math.sqrt(192.0)

    # Edge cases: L=0, L=1, L=17 (non-multiple of page_size=16)
    for ename, sl_list, ps in [
        ("edge_empty_and_single", [0, 1], 16),
        ("edge_irregular_l17", [17, 33, 5], 16),
    ]:
        torch.manual_seed(910 + len(sl_list))
        B, H = len(sl_list), 8
        mp = 4
        np_ = B * mp + 4
        qn = (torch.randn(B, H, 512, device=dev) * 0.15).to(torch.bfloat16)
        qp = (torch.randn(B, H, 64, device=dev) * 0.2).to(torch.bfloat16)
        ck = (torch.randn(np_, ps, 512, device=dev) * 0.15).to(torch.bfloat16)
        kp = (torch.randn(np_, ps, 64, device=dev) * 0.2).to(torch.bfloat16)
        pt = torch.randperm(np_, device=dev, dtype=torch.int32)[:B*mp].view(B, mp).contiguous()
        sl = torch.tensor(sl_list, dtype=torch.int32, device=dev)
        y_ref = ref_eager(qn, qp, ck, kp, pt, sl, sm_scale)
        y_op = mla_paged_decode_absorbed(qn, qp, ck, kp, pt, sl, sm_scale)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    cases = [
        ("decode_b4_h32_s512_ps16",   4,  32,  512, 16),
        ("decode_b8_h64_s1024_ps16",  8,  64, 1024, 16),
        ("decode_b4_h128_s1024_ps32", 4, 128, 1024, 32),
        ("decode_b8_h128_s2048_ps32", 8, 128, 2048, 32),
        ("decode_b16_h64_s2048_ps16", 16, 64, 2048, 16),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, max_s, ps) in enumerate(cases):
        torch.manual_seed(201 + idx)
        mp = (max_s + ps - 1) // ps
        np_ = B * mp + 16
        qn = (torch.randn(B, H, 512, device=dev) * 0.15).to(torch.bfloat16)
        qp = (torch.randn(B, H, 64, device=dev) * 0.2).to(torch.bfloat16)
        ck = (torch.randn(np_, ps, 512, device=dev) * 0.15).to(torch.bfloat16)
        kp = (torch.randn(np_, ps, 64, device=dev) * 0.2).to(torch.bfloat16)
        pt = torch.randperm(np_, device=dev, dtype=torch.int32)[:B*mp].view(B, mp).contiguous()
        sl = torch.linspace(max_s // 2, max_s, B, device=dev).to(torch.int32)

        y_ref = ref_eager(qn, qp, ck, kp, pt, sl, sm_scale)
        y_op = mla_paged_decode_absorbed(qn, qp, ck, kp, pt, sl, sm_scale)
        torch.npu.synchronize()
        ok, info = check_output(y_op, y_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return

        t_op = bench_us(lambda: mla_paged_decode_absorbed(qn, qp, ck, kp, pt, sl, sm_scale), warmup=2, iters=6)
        t_eg = bench_us(lambda: ref_eager(qn, qp, ck, kp, pt, sl, sm_scale), warmup=2, iters=6)
        roof = roofline_us(B, H, sl)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        h_ratio = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(h_ratio)
        per_case.append({
            "name": name, "accuracy": info, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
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
