import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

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
    banned = {"argsort", "bmm", "cdist", "einsum", "gather", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sort", "topk"}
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

def ref_cagra(queries, dataset, graph, seeds, topk, beam_w, max_iters):
    Q, D = queries.shape
    N = dataset.shape[0]
    dev = queries.device
    visited = torch.zeros((Q, N), dtype=torch.bool, device=dev)
    f_id = torch.full((Q, beam_w), -1, dtype=torch.int32, device=dev)
    f_dist = torch.full((Q, beam_w), float("inf"), dtype=torch.float32, device=dev)
    f_exp = torch.ones((Q, beam_w), dtype=torch.bool, device=dev)
    ar_q = torch.arange(Q, device=dev)

    for s in range(beam_w):
        sv = seeds[:, s].long()
        ok = (seeds[:, s] >= 0) & (seeds[:, s] < N) & (~visited[ar_q, sv.clamp(0, N - 1)])
        visited[ar_q, sv.clamp(0, N - 1)] |= ok
        vecs = dataset[sv.clamp(0, N - 1)]
        dists = ((queries - vecs) ** 2).sum(dim=-1)
        f_id[:, s] = torch.where(ok, seeds[:, s], torch.full_like(seeds[:, s], -1))
        f_dist[:, s] = torch.where(ok, dists, torch.full_like(dists, float("inf")))
        f_exp[:, s] = ~ok

    o1 = torch.argsort(f_id, dim=-1, stable=True)
    f_id = f_id.gather(1, o1); f_dist = f_dist.gather(1, o1); f_exp = f_exp.gather(1, o1)
    o2 = torch.argsort(f_dist, dim=-1, stable=True)
    f_id = f_id.gather(1, o2); f_dist = f_dist.gather(1, o2); f_exp = f_exp.gather(1, o2)

    deg = graph.shape[1]
    for _ in range(max_iters):
        unexp = ~f_exp
        has_unexp = unexp.any(dim=-1)
        if not has_unexp.any():
            break
        pos = unexp.int().argmax(dim=-1)
        u = f_id[ar_q, pos]
        f_exp[ar_q, pos] = True
        nbrs = graph[u.clamp(0, N - 1).long()]
        cand_id = torch.full((Q, deg), -1, dtype=torch.int32, device=dev)
        cand_dist = torch.full((Q, deg), float("inf"), dtype=torch.float32, device=dev)
        cand_exp = torch.ones((Q, deg), dtype=torch.bool, device=dev)
        for e in range(deg):
            nv = nbrs[:, e].long()
            ok = has_unexp & (nbrs[:, e] >= 0) & (nbrs[:, e] < N) & (~visited[ar_q, nv.clamp(0, N - 1)])
            visited[ar_q, nv.clamp(0, N - 1)] |= ok
            vecs = dataset[nv.clamp(0, N - 1)]
            dval = ((queries - vecs) ** 2).sum(dim=-1)
            cand_id[:, e] = torch.where(ok, nbrs[:, e], torch.full_like(nbrs[:, e], -1))
            cand_dist[:, e] = torch.where(ok, dval, torch.full_like(dval, float("inf")))
            cand_exp[:, e] = ~ok
        all_id = torch.cat([f_id, cand_id], dim=1)
        all_dist = torch.cat([f_dist, cand_dist], dim=1)
        all_exp = torch.cat([f_exp, cand_exp], dim=1)
        o1 = torch.argsort(all_id, dim=-1, stable=True)
        all_id = all_id.gather(1, o1); all_dist = all_dist.gather(1, o1); all_exp = all_exp.gather(1, o1)
        o2 = torch.argsort(all_dist, dim=-1, stable=True)
        all_id = all_id.gather(1, o2); all_dist = all_dist.gather(1, o2); all_exp = all_exp.gather(1, o2)
        f_id = all_id[:, :beam_w]; f_dist = all_dist[:, :beam_w]; f_exp = all_exp[:, :beam_w]
    return f_id[:, :topk].contiguous(), f_dist[:, :topk].contiguous()

def roofline_us(Q, D, deg, topk, beam_w, max_iters):
    n_evals = Q * (beam_w + max_iters * deg)
    bytes_rw = (Q * D + n_evals * D + Q * max_iters * deg + Q * beam_w + Q * topk * 2) * 4
    flops = n_evals * (3.0 * D)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def check_match(g_ids, g_dst, r_ids, r_dst):
    if g_ids.shape != r_ids.shape or g_dst.shape != r_dst.shape:
        return False, f"shape mismatch {g_ids.shape} vs {r_ids.shape}"
    if not torch.equal(g_ids, r_ids):
        mism = (g_ids != r_ids).sum().item()
        return False, f"id mismatch count={mism}"
    fin = torch.isfinite(r_dst)
    if not torch.equal(torch.isfinite(g_dst), fin):
        return False, "inf mask mismatch"
    err = (g_dst[fin] - r_dst[fin]).abs().max().item() if fin.any() else 0.0
    if err > 1e-3:
        return False, f"dist max_err={err:.3e}"
    return True, f"exact_ids max_err={err:.2e}"

def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0}, {"anti_cheat_msg": ac_msg})
        return
    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import cagra_graph_beam_search
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: duplicate seeds, small isolated graph (< topk reachable -> -1/+inf padding), exact distance ties
    torch.manual_seed(999)
    q_e = torch.zeros((4, 64), dtype=torch.float32, device=dev)
    d_e = torch.ones((12, 64), dtype=torch.float32, device=dev)
    d_e[5] = 0.0
    g_e = torch.zeros((12, 16), dtype=torch.int32, device=dev)
    g_e[0, :] = 0  # isolated self-loop -> only 1 reachable node if seed is all 0s!
    for u in range(1, 12):
        g_e[u, :] = torch.arange(16, dtype=torch.int32, device=dev) % 12
    s_e = torch.tensor([
        [0]*16,
        [3, 3, 2, 1, 5, 5, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0],
        [7, 6, 5, 4, 3, 2, 1, 0, 8, 9, 10, 11, 0, 1, 2, 3],
        [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8],
    ], dtype=torch.int32, device=dev)
    r_id_e, r_d_e = ref_cagra(q_e, d_e, g_e, s_e, 8, 16, 4)
    g_id_e, g_d_e = cagra_graph_beam_search(q_e, d_e, g_e, s_e, 8, 16, 4)
    torch.npu.synchronize()
    ok_e, msg_e = check_match(g_id_e, g_d_e, r_id_e, r_d_e)
    if not ok_e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": msg_e})
        return

    cases = [
        ("cagra_q128_n4096_d64_deg16",       128,  4096,  64, 16, 16, 32,  8),
        ("cagra_q256_n8192_d128_deg16",      256,  8192, 128, 16, 16, 32, 10),
        ("cagra_q512_n16384_d128_deg32",     512, 16384, 128, 32, 16, 32, 12),
        ("cagra_q256_n16384_d64_deg32",      256, 16384,  64, 32, 16, 32, 12),
        ("cagra_q512_n8192_d128_deg16_it8",  512,  8192, 128, 16, 16, 32,  8),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for i, (name, Q, N, D, deg, topk, bw, iters) in enumerate(cases):
        torch.manual_seed(4200 + i)
        queries = torch.randn(Q, D, dtype=torch.float32, device=dev)
        dataset = torch.randn(N, D, dtype=torch.float32, device=dev)
        graph = torch.randint(0, N, (N, deg), dtype=torch.int32, device=dev)
        seeds = torch.randint(0, N, (Q, bw), dtype=torch.int32, device=dev)
        r_ids, r_dst = ref_cagra(queries, dataset, graph, seeds, topk, bw, iters)
        g_ids, g_dst = cagra_graph_beam_search(queries, dataset, graph, seeds, topk, bw, iters)
        torch.npu.synchronize()
        ok, info = check_match(g_ids, g_dst, r_ids, r_dst)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_case": name, "reason": info})
            return
        t_op = bench_us(lambda: cagra_graph_beam_search(queries, dataset, graph, seeds, topk, bw, iters), 3, 10)
        t_eg = bench_us(lambda: ref_cagra(queries, dataset, graph, seeds, topk, bw, iters), 1, 3)
        roof = roofline_us(Q, D, deg, topk, bw, iters)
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
