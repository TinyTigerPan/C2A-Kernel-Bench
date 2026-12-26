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
    banned = {"argsort", "bmm", "einsum", "gather", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "scatter", "scatter_", "sigmoid", "softmax", "sort", "topk"}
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

def ref_eager(logits, bias, scaling=2.5):
    M, E = logits.shape
    scores = torch.sigmoid(logits.float())
    biased = scores + bias.float().unsqueeze(0)
    g_biased = biased.view(M, 8, 32)
    g_top2 = torch.topk(g_biased, k=2, dim=-1, largest=True, sorted=False).values.sum(dim=-1)
    _, g_order = torch.sort(g_top2, dim=-1, descending=True, stable=True)
    top_g = g_order[:, :4]
    g_mask = torch.zeros(M, 8, dtype=torch.bool, device=logits.device)
    g_mask.scatter_(1, top_g, True)
    masked = biased.masked_fill(~g_mask.unsqueeze(-1).expand(M, 8, 32).reshape(M, 256), float("-inf"))
    _, top_ids = torch.sort(masked, dim=-1, descending=True, stable=True)
    top_ids = top_ids[:, :8].to(torch.int32)
    sel_scores = scores.gather(1, top_ids.long())
    weights = (sel_scores / (sel_scores.sum(dim=-1, keepdim=True) + 1e-20)) * scaling
    return weights, top_ids

def roofline_us(M):
    bytes_rw = (M * 256 + 256 + M * 8 * 2) * 4.0
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

def bench_us(fn, warmup=5, iters=20):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_out(w_op, i_op, w_ref, i_ref):
    if w_op.shape != w_ref.shape or i_op.shape != i_ref.shape:
        return False, f"shape mismatch {w_op.shape} {i_op.shape}"
    if w_op.dtype != torch.float32 or i_op.dtype != torch.int32:
        return False, f"dtype mismatch {w_op.dtype} {i_op.dtype}"
    if not torch.isfinite(w_op).all():
        return False, "non-finite weights"
    if not torch.equal(i_op, i_ref):
        mism = (i_op != i_ref).float().mean().item()
        return False, f"topk_ids mismatch rate={mism:.4e}"
    rel_l2 = ((w_op - w_ref).norm() / w_ref.norm().clamp_min(1e-8)).item()
    ok_close = torch.allclose(w_op, w_ref, atol=1e-4, rtol=1e-4)
    if not (ok_close and rel_l2 <= 1e-4):
        return False, f"max_abs={(w_op-w_ref).abs().max().item():.4e} rel_l2={rel_l2:.4e}"
    return True, f"exact_ids=1.0 rel_l2={rel_l2:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import moe_grouped_topk_noaux
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: M=1, M=7, exact tie-breaking, extreme logits (-50/+50)
    edge_specs = [
        ("edge_m1", 1, "normal", 2.5),
        ("edge_m7", 7, "normal", 1.8),
        ("edge_exact_tie", 16, "tie", 2.5),
        ("edge_extreme", 32, "extreme", 2.5),
    ]
    for ename, M, mode, sc in edge_specs:
        torch.manual_seed(900 + M)
        if mode == "tie":
            logits = torch.zeros(M, 256, dtype=torch.float32, device=dev)
            bias = torch.zeros(256, dtype=torch.float32, device=dev)
        elif mode == "extreme":
            logits = torch.full((M, 256), -50.0, dtype=torch.float32, device=dev)
            logits[:, 130:134] = 50.0
            bias = torch.linspace(-0.1, 0.1, 256, dtype=torch.float32, device=dev)
        else:
            logits = torch.randn(M, 256, dtype=torch.float32, device=dev) * 1.5
            bias = torch.randn(256, dtype=torch.float32, device=dev) * 0.2
        w_ref, i_ref = ref_eager(logits, bias, sc)
        w_op, i_op = moe_grouped_topk_noaux(logits, bias, sc)
        torch.npu.synchronize()
        ok, info = check_out(w_op, i_op, w_ref, i_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "detail": info})
            return

    # 3 public + 2 hidden cases
    cases = [
        ("decode_m64_e256", 64),
        ("decode_m512_e256", 512),
        ("prefill_m4096_e256", 4096),
        ("prefill_m8192_e256", 8192),
        ("prefill_m16384_e256", 16384),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M) in enumerate(cases):
        torch.manual_seed(101 + idx)
        logits = torch.randn(M, 256, dtype=torch.float32, device=dev) * 1.5
        bias = torch.randn(256, dtype=torch.float32, device=dev) * 0.2
        w_ref, i_ref = ref_eager(logits, bias, 2.5)
        w_op, i_op = moe_grouped_topk_noaux(logits, bias, 2.5)
        torch.npu.synchronize()
        ok, info = check_out(w_op, i_op, w_ref, i_ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "detail": info})
            return
        t_op = bench_us(lambda: moe_grouped_topk_noaux(logits, bias, 2.5), warmup=5, iters=20)
        t_eg = bench_us(lambda: ref_eager(logits, bias, 2.5), warmup=5, iters=20)
        roof = roofline_us(M)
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
