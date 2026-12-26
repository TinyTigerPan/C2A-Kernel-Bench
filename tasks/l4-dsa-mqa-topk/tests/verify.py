import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
H_IDX = 32
D_HEAD = 128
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
    banned = {"argsort", "bmm", "einsum", "linear", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "relu", "scaled_dot_product_attention", "sort", "topk"}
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

def ref_scores_and_topk(q, k, scales, weights, starts, ends, topk):
    R = q.size(0)
    S = k.size(0)
    logits = torch.matmul(q.reshape(R * H_IDX, D_HEAD), k.t()).reshape(R, H_IDX, S).float()
    scores = (F.relu(logits) * weights.unsqueeze(-1)).sum(dim=1) * scales.unsqueeze(0)
    pos = torch.arange(S, device=q.device, dtype=torch.int32).unsqueeze(0)
    mask = (pos >= starts.unsqueeze(1)) & (pos < ends.unsqueeze(1))
    masked = scores.masked_fill(~mask, float("-inf"))
    k_eff = min(topk, S)
    vals, idx = torch.topk(masked, k_eff, dim=-1, largest=True, sorted=False)
    idx = idx.to(torch.int32)
    idx = torch.where(vals == float("-inf"), torch.full_like(idx, -1), idx)
    if k_eff < topk:
        pad = torch.full((R, topk - k_eff), -1, dtype=torch.int32, device=q.device)
        idx = torch.cat([idx, pad], dim=-1)
    return scores, idx

def check_topk_quality(got_idx, ref_scores, starts, ends, topk):
    R = int(ref_scores.shape[0])
    if not isinstance(got_idx, torch.Tensor):
        return False, f"expected torch.Tensor, got {type(got_idx).__name__}"
    if tuple(got_idx.shape) != (R, topk):
        return False, f"shape mismatch: got {tuple(got_idx.shape)}, expected {(R, topk)}"
    if got_idx.dtype != torch.int32:
        return False, f"dtype mismatch: got {got_idx.dtype}, expected torch.int32"
    if got_idx.device != ref_scores.device:
        return False, f"device mismatch: got {got_idx.device}, expected {ref_scores.device}"
    got_cpu = got_idx.cpu()
    sc_cpu = ref_scores.cpu()
    st_cpu = starts.cpu().tolist()
    en_cpu = ends.cpu().tolist()
    min_recall = 1.0
    min_ratio = 1.0
    max_boundary_viol = 0.0
    for r in range(R):
        s, e = st_cpu[r], en_cpu[r]
        n_vis = max(0, e - s)
        exp_valid = min(n_vis, topk)
        row_got = got_cpu[r].tolist()
        if len(row_got) != topk:
            return False, f"row {r}: len {len(row_got)} != {topk}"
        valid = [x for x in row_got if x != -1]
        if len(valid) != exp_valid:
            return False, f"row {r}: valid count {len(valid)} != {exp_valid}"
        if len(set(valid)) != len(valid):
            return False, f"row {r}: duplicate indices"
        if any(x < s or x >= e for x in valid):
            return False, f"row {r}: out-of-range index for [{s}, {e})"
        if exp_valid == 0 or exp_valid == n_vis:
            continue
        vis_scores = sc_cpu[r, s:e]
        ref_vals, ref_rel_idx = torch.topk(vis_scores, exp_valid, largest=True, sorted=True)
        ref_set = set((ref_rel_idx + s).tolist())
        recall = len(ref_set.intersection(valid)) / exp_valid
        min_recall = min(min_recall, recall)
        kth_val = ref_vals[-1].item()
        max_abs = max(vis_scores.abs().max().item(), 1.0)
        got_vals = sc_cpu[r, valid]
        viol = max(0.0, (kth_val - got_vals.min().item()) / max_abs)
        max_boundary_viol = max(max_boundary_viol, viol)
        ref_mean = ref_vals.mean().item()
        got_mean = got_vals.mean().item()
        if abs(ref_mean) > 1e-4:
            min_ratio = min(min_ratio, got_mean / ref_mean)
    ok = (min_recall >= 0.995) and (max_boundary_viol <= 1.0e-2) and (min_ratio >= 0.9995)
    return ok, f"recall={min_recall:.4f} ratio={min_ratio:.5f} bviol={max_boundary_viol:.2e}"

def roofline_us(rows, keys, starts, ends, topk):
    bytes_rw = (rows * H_IDX * D_HEAD + keys * D_HEAD) * 2 + (keys + rows * H_IDX + rows * 2 + rows * topk) * 4
    vis_sum = int((ends - starts).clamp(min=0).sum().item())
    flops = 2.0 * vis_sum * H_IDX * D_HEAD
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=12):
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
        from solution import dsa_fused_mqa_topk
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: ragged starts>0, visible < topk, empty visible range, topk=1024
    torch.manual_seed(777)
    q_e = torch.randn(5, H_IDX, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
    k_e = torch.randn(2500, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
    sc_e = torch.rand(2500, dtype=torch.float32, device=dev) + 0.5
    w_e = torch.rand(5, H_IDX, dtype=torch.float32, device=dev) + 0.1
    st_e = torch.tensor([0, 17, 500, 100, 2000], dtype=torch.int32, device=dev)
    en_e = torch.tensor([0, 200, 2400, 1124, 2499], dtype=torch.int32, device=dev)
    ref_sc_e, _ = ref_scores_and_topk(q_e, k_e, sc_e, w_e, st_e, en_e, 1024)
    got_e = dsa_fused_mqa_topk(q_e, k_e, sc_e, w_e, st_e, en_e, 1024)
    torch.npu.synchronize()
    ok_e, msg_e = check_topk_quality(got_e, ref_sc_e, st_e, en_e, 1024)
    if not ok_e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": msg_e})
        return

    cases = [
        ("prefill_r16_k8192_top2048",   16,  8192,  2048),
        ("prefill_r64_k16384_top2048",  64,  16384, 2048),
        ("prefill_r128_k16384_top2048", 128, 16384, 2048),
        ("prefill_r32_k32768_top2048",  32,  32768, 2048),
        ("prefill_r64_k8192_top512",    64,  8192,  512),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, R, S, K) in enumerate(cases):
        torch.manual_seed(3030 + idx)
        q = torch.randn(R, H_IDX, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
        k = torch.randn(S, D_HEAD, dtype=torch.bfloat16, device=dev) * 0.2
        scales = torch.rand(S, dtype=torch.float32, device=dev) + 0.5
        weights = torch.rand(R, H_IDX, dtype=torch.float32, device=dev) + 0.1
        starts = torch.zeros(R, dtype=torch.int32, device=dev)
        ends = torch.linspace(max(K + 512, S // 2), S, R, dtype=torch.int32, device=dev)

        ref_sc, _ = ref_scores_and_topk(q, k, scales, weights, starts, ends, K)
        got = dsa_fused_mqa_topk(q, k, scales, weights, starts, ends, K)
        torch.npu.synchronize()
        ok, info = check_topk_quality(got, ref_sc, starts, ends, K)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return

        t_op = bench_us(lambda: dsa_fused_mqa_topk(q, k, scales, weights, starts, ends, K), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_scores_and_topk(q, k, scales, weights, starts, ends, K), warmup=3, iters=10)
        roof = roofline_us(R, S, starts, ends, K)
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
