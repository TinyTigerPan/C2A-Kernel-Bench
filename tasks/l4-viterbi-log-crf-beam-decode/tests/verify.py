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
    banned = {"amax", "argmax", "gather", "max", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "topk"}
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

def ref_viterbi(trans_scores, init_scores):
    B, T, S, K = trans_scores.shape
    stride = S >> 2
    dev = trans_scores.device
    scores = init_scores.clone()
    bps = torch.empty((B, T, S), dtype=torch.int64, device=dev)
    for t in range(T):
        sc4 = scores.view(B, 4, stride, 1)
        tr4 = trans_scores[:, t].view(B, 4, stride, 4)
        cand = (sc4 + tr4).view(B, 4, S)
        scores, bp = cand.max(dim=1)
        bps[:, t] = bp
    best_score, cur_s = scores.max(dim=-1)
    best_path = torch.empty((B, T), dtype=torch.int32, device=dev)
    ar_b = torch.arange(B, device=dev)
    for t in range(T - 1, -1, -1):
        best_path[:, t] = (cur_s & 3).to(torch.int32)
        r = bps[ar_b, t, cur_s]
        cur_s = (cur_s >> 2) + r * stride
    return best_path, best_score

def roofline_us(B, T, S):
    bytes_rw = (B * T * S * 4 + B * S + B * T + B) * 4
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_match(g_path, g_sc, r_path, r_sc):
    if g_path.shape != r_path.shape or g_sc.shape != r_sc.shape:
        return False, f"shape mismatch {g_path.shape}/{g_sc.shape}"
    if not torch.equal(g_path, r_path):
        mism = (g_path != r_path).sum().item()
        return False, f"path mismatch count={mism}"
    err = (g_sc - r_sc).abs().max().item()
    if err > 1e-3:
        return False, f"score max_err={err:.3e}"
    return True, f"exact_path max_err={err:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import viterbi_log_crf_decode
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: exact tie-breaking (all zero scores -> must pick smallest predecessor -> all 0s), T=1, negative scores
    tr_e = torch.zeros((3, 17, 256, 4), dtype=torch.float32, device=dev)
    in_e = torch.zeros((3, 256), dtype=torch.float32, device=dev)
    tr_e[1] = -5.0
    in_e[1] = -10.0
    torch.manual_seed(77)
    tr_e[2] = torch.randn(17, 256, 4, dtype=torch.float32, device=dev)
    in_e[2] = torch.randn(256, dtype=torch.float32, device=dev)
    rp_e, rs_e = ref_viterbi(tr_e, in_e)
    gp_e, gs_e = viterbi_log_crf_decode(tr_e, in_e)
    torch.npu.synchronize()
    ok_e, msg_e = check_match(gp_e, gs_e, rp_e, rs_e)
    if not ok_e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": msg_e})
        return

    cases = [
        ("viterbi_b32_t256_s256",   32, 256,  256),
        ("viterbi_b40_t512_s256",   40, 512,  256),
        ("viterbi_b40_t256_s1024",  40, 256, 1024),
        ("viterbi_b80_t512_s256",   80, 512,  256),
        ("viterbi_b20_t512_s1024",  20, 512, 1024),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for i, (name, B, T, S) in enumerate(cases):
        torch.manual_seed(4400 + i)
        trans = torch.randn(B, T, S, 4, dtype=torch.float32, device=dev)
        init = torch.randn(B, S, dtype=torch.float32, device=dev)
        r_path, r_sc = ref_viterbi(trans, init)
        g_path, g_sc = viterbi_log_crf_decode(trans, init)
        torch.npu.synchronize()
        ok, info = check_match(g_path, g_sc, r_path, r_sc)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": info})
            return

        t_op = bench_us(lambda: viterbi_log_crf_decode(trans, init), 3, 10)
        t_eg = bench_us(lambda: ref_viterbi(trans, init), 1, 3)
        roof = roofline_us(B, T, S)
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
