import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_OPS_PEAK = 9.2e12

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
    banned = {"argmin", "argsort", "bitwise_left_shift", "bitwise_right_shift", "bitwise_xor", "min", "minimum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "sort", "topk", "unfold", "where"}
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

def ref_eager(seqs_packed, k=31, w=19):
    B, L_bytes = seqs_packed.shape
    L = L_bytes * 4
    s = seqs_packed.to(torch.int64)
    bases = torch.stack([s & 3, (s >> 2) & 3, (s >> 4) & 3, (s >> 6) & 3], dim=-1).reshape(B, L)
    n_kmer = L - k + 1
    mask = (1 << (2 * k)) - 1
    fwd = torch.zeros((B, n_kmer), dtype=torch.int64, device=seqs_packed.device)
    rev = torch.zeros((B, n_kmer), dtype=torch.int64, device=seqs_packed.device)
    for t in range(k):
        b_slice = bases[:, t:t + n_kmer]
        fwd = (fwd << 2) | b_slice
        rev = rev | ((b_slice ^ 3) << (2 * t))
    canon = torch.minimum(fwd, rev)
    h = (~canon + (canon << 21)) & mask
    h = h ^ (h >> 24)
    h = ((h + (h << 3)) + (h << 8)) & mask
    h = h ^ (h >> 14)
    h = ((h + (h << 2)) + (h << 4)) & mask
    h = h ^ (h >> 28)
    h = (h + (h << 31)) & mask

    n_win = n_kmer - w + 1
    best_h = h[:, :n_win].clone()
    best_p = torch.arange(n_win, device=seqs_packed.device, dtype=torch.int32).unsqueeze(0).expand(B, n_win).clone()
    for d in range(1, w):
        cand = h[:, d:d + n_win]
        better = cand < best_h
        best_h = torch.where(better, cand, best_h)
        best_p = torch.where(better, torch.arange(d, d + n_win, device=seqs_packed.device, dtype=torch.int32).unsqueeze(0), best_p)
    return best_h, best_p

def roofline_us(B, L_bytes, k, w):
    L = L_bytes * 4
    n_kmer = L - k + 1
    n_win = n_kmer - w + 1
    bytes_rw = B * (L_bytes + n_win * 12)
    ops = B * n_kmer * 24.0
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_OPS_PEAK) * 1e6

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
        from solution import kmer_minimizer_minhash
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: non-aligned small k/w, all-zero poly-A tie-breaking, single read
    edge_specs = [
        ("edge_small_k15_w5", 3, 16, 15, 5, "rand"),
        ("edge_polyA_ties",   2, 32, 31, 19, "zeros"),
        ("edge_single_read",  1, 64, 31, 19, "rand"),
    ]
    for ename, B, Lb, k, w, mode in edge_specs:
        torch.manual_seed(900 + Lb)
        if mode == "zeros":
            x = torch.zeros((B, Lb), dtype=torch.uint8, device=dev)
        else:
            x = torch.randint(0, 256, (B, Lb), dtype=torch.uint8, device=dev)
        rh, rp = ref_eager(x, k, w)
        oh, op = kmer_minimizer_minhash(x, k, w)
        torch.npu.synchronize()
        if oh.dtype != torch.int64 or op.dtype != torch.int32 or not (torch.equal(oh, rh) and torch.equal(op, rp)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "h_match": bool(torch.equal(oh, rh)), "p_match": bool(torch.equal(op, rp)),
            })
            return

    cases = [
        ("reads_64x1024",   64,  256, 31, 19),
        ("reads_128x2048", 128,  512, 31, 19),
        ("reads_256x4096", 256, 1024, 31, 19),
        ("reads_256x8192", 256, 2048, 31, 19),
        ("reads_256x16384",256, 4096, 31, 19),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, Lb, k, w) in enumerate(cases):
        torch.manual_seed(1000 + idx)
        x = torch.randint(0, 256, (B, Lb), dtype=torch.uint8, device=dev)
        rh, rp = ref_eager(x, k, w)
        oh, op = kmer_minimizer_minhash(x, k, w)
        torch.npu.synchronize()
        if oh.dtype != torch.int64 or op.dtype != torch.int32 or not (torch.equal(oh, rh) and torch.equal(op, rp)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "h_match": bool(torch.equal(oh, rh)), "p_match": bool(torch.equal(op, rp)),
            })
            return

        t_op = bench_us(lambda: kmer_minimizer_minhash(x, k, w), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(x, k, w), warmup=2, iters=5)
        roof = roofline_us(B, Lb, k, w)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        h100_us = h100_base[name]["h100_cuda_us"]
        hr = h100_us / t_op
        sps.append(sp); haps.append(hap); ops.append(t_op); hratios.append(hr)
        per_case.append({
            "name": name, "ascend_op_us": round(t_op, 3), "ascend_eager_us": round(t_eg, 3),
            "roofline_us": round(roof, 3), "hap_pct": round(hap, 2),
            "speedup_vs_eager": round(sp, 3), "h100_cuda_us": h100_us, "h100_over_ascend": round(hr, 3),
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
