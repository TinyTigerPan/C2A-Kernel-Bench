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
    banned = {"argsort", "bincount", "cumsum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "repeat_interleave", "scaled_dot_product_attention", "scatter", "scatter_", "sort"}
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

def ref_eager(topk_ids, num_experts, block_size, sorted_token_ids, expert_ids, num_tokens_post_pad):
    flat = topk_ids.view(-1)
    numel = flat.numel()
    dev = flat.device
    if numel == 0:
        num_tokens_post_pad.zero_()
        sorted_token_ids.fill_(0)
        expert_ids.fill_(-1)
        return
    valid = (flat >= 0) & (flat < num_experts)
    v_ids = flat[valid].long()
    v_idx = torch.arange(numel, device=dev, dtype=torch.int32)[valid]
    counts = torch.bincount(v_ids, minlength=num_experts).to(torch.int32)
    padded = ((counts + block_size - 1) // block_size) * block_size
    cumsum = torch.zeros(num_experts + 1, device=dev, dtype=torch.int32)
    cumsum[1:] = torch.cumsum(padded, dim=0)
    num_tokens_post_pad[0] = cumsum[num_experts]
    sorted_token_ids.fill_(numel)
    expert_ids.fill_(-1)
    blk_counts = (padded // block_size).long()
    active_e = torch.arange(num_experts, device=dev, dtype=torch.int32)
    exp_blocks = torch.repeat_interleave(active_e, blk_counts)
    if exp_blocks.numel() > 0:
        expert_ids[:exp_blocks.numel()] = exp_blocks
    if v_ids.numel() > 0:
        order = torch.argsort(v_ids, stable=True)
        s_e = v_ids[order]
        s_tok = v_idx[order]
        counts_cs = torch.zeros(num_experts + 1, device=dev, dtype=torch.long)
        counts_cs[1:] = torch.cumsum(counts.long(), dim=0)
        ranks = torch.arange(s_e.numel(), device=dev, dtype=torch.long) - counts_cs[s_e]
        sorted_token_ids[cumsum[s_e].long() + ranks] = s_tok

def check_exact(topk_ids, num_experts, block_size, s_op, e_op, n_op):
    flat = topk_ids.view(-1).cpu().tolist()
    numel = len(flat)
    buckets = [[] for _ in range(num_experts)]
    for i, e in enumerate(flat):
        if 0 <= e < num_experts:
            buckets[e].append(i)
    cs = [0]
    exp_blocks = []
    for e in range(num_experts):
        p = ((len(buckets[e]) + block_size - 1) // block_size) * block_size
        cs.append(cs[-1] + p)
        exp_blocks.extend([e] * (p // block_size))
    tot = cs[-1]
    if n_op.item() != tot:
        return False, f"total mismatch: {n_op.item()} vs {tot}"
    e_list = e_op.cpu().tolist()
    exp_full = exp_blocks + [-1] * (len(e_list) - len(exp_blocks))
    if e_list != exp_full:
        return False, "expert_ids mismatch"
    s_list = s_op.cpu().tolist()
    for e in range(num_experts):
        st, ed = cs[e], cs[e + 1]
        cnt = len(buckets[e])
        if sorted(s_list[st:st + cnt]) != buckets[e]:
            return False, f"bucket mismatch expert {e}"
        if any(v != numel for v in s_list[st + cnt:ed]):
            return False, f"padding mismatch expert {e}"
    if any(v != numel for v in s_list[tot:]):
        return False, "trailing sentinel mismatch"
    return True, "ok"

def roofline_us(numel, max_pad, max_blk):
    bytes_rw = (numel + max_pad + max_blk + 1) * 4.0
    return (bytes_rw / HBM_PEAK_BPS) * 1e6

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
        from solution import moe_align_block_size
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: empty M=0, M=1, skewed routing, invalid IDs (-1 and >= E), odd M/E
    edge_cases = [
        ("edge_m0",      torch.empty((0, 8), dtype=torch.int32, device=dev), 64, 64),
        ("edge_m1_k1",   torch.tensor([[5]], dtype=torch.int32, device=dev), 16, 32),
        ("edge_skewed",  torch.zeros((150, 4), dtype=torch.int32, device=dev), 32, 64),
        ("edge_invalid", torch.tensor([[-1, 0, 16, 3], [2, -5, 3, 99]], dtype=torch.int32, device=dev), 16, 32),
        ("edge_odd_37",  torch.randint(0, 24, (37, 5), dtype=torch.int32, device=dev), 24, 32),
    ]
    for ename, tk, E, B in edge_cases:
        numel = tk.numel()
        max_pad = max(B, ((numel + E * (B - 1)) // B) * B)
        max_blk = max_pad // B
        s = torch.full((max_pad,), -99, dtype=torch.int32, device=dev)
        e = torch.full((max_blk,), -99, dtype=torch.int32, device=dev)
        n = torch.full((1,), -99, dtype=torch.int32, device=dev)
        moe_align_block_size(tk, E, B, s, e, n)
        torch.npu.synchronize()
        ok, msg = check_exact(tk, E, B, s, e, n)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename, "reason": msg})
            return

    cases = [
        ("decode_32_k8_E128_B64",    32,   8, 128, 64),
        ("decode_128_k8_E128_B64",   128,  8, 128, 64),
        ("prefill_1024_k8_E128_B64", 1024, 8, 128, 64),
        ("prefill_4096_k8_E256_B128", 4096, 8, 256, 128),
        ("prefill_2048_k6_E64_B64",  2048, 6, 64,  64),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, K, E, B) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        tk = torch.randint(0, E, (M, K), dtype=torch.int32, device=dev)
        max_pad = ((M * K + E * (B - 1)) // B) * B
        max_blk = max_pad // B
        s_op = torch.full((max_pad,), -99, dtype=torch.int32, device=dev)
        e_op = torch.full((max_blk,), -99, dtype=torch.int32, device=dev)
        n_op = torch.full((1,), -99, dtype=torch.int32, device=dev)
        moe_align_block_size(tk, E, B, s_op, e_op, n_op)
        torch.npu.synchronize()
        ok, msg = check_exact(tk, E, B, s_op, e_op, n_op)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": msg})
            return

        s_eg = torch.empty_like(s_op); e_eg = torch.empty_like(e_op); n_eg = torch.empty_like(n_op)
        t_op = bench_us(lambda: moe_align_block_size(tk, E, B, s_op, e_op, n_op), warmup=10, iters=30)
        t_eg = bench_us(lambda: ref_eager(tk, E, B, s_eg, e_eg, n_eg), warmup=5, iters=15)
        roof = roofline_us(M * K, max_pad, max_blk)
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
