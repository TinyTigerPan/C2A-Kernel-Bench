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
    banned = {"argmax", "clamp", "maximum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "where"}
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

def make_dna(B, L, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randint(0, 4, (B, L), generator=g, dtype=torch.uint8)
    t = q.clone()
    mut = torch.rand((B, L), generator=g) < 0.22
    rand_b = torch.randint(0, 4, (B, L), generator=g, dtype=torch.uint8)
    t = torch.where(mut, rand_b, t)
    for b in range(0, B, 2):
        sh = (b % 5) + 1
        if sh < L:
            t[b, sh:] = t[b, :-sh].clone()
    return q.to(dev).contiguous(), t.to(dev).contiguous()

def ref_eager(query, target, match_score=2, mismatch_pen=-3, gap_open=-5, gap_ext=-1, band_w=32):
    B, L = query.shape
    device = query.device
    if B == 0:
        return torch.empty((0,), dtype=torch.int32, device=device), torch.empty((0, 2), dtype=torch.int32, device=device)
    W_pad = 2 * band_w + 3
    H_d2 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    H_d1 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    E_d1 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    F_d1 = torch.zeros((B, W_pad), dtype=torch.int32, device=device)
    best_key = torch.zeros((B,), dtype=torch.int64, device=device)
    for d in range(2, 2 * L + 1):
        i_min = max(1, (d - band_w + 1) // 2, d - L)
        i_max = min(L, (d + band_w) // 2, d - 1)
        if i_min > i_max:
            H_d2, H_d1 = H_d1, torch.zeros_like(H_d1)
            E_d1 = torch.zeros_like(E_d1); F_d1 = torch.zeros_like(F_d1)
            continue
        i_vec = torch.arange(i_min, i_max + 1, device=device, dtype=torch.long)
        j_vec = d - i_vec
        k_vec = i_vec - j_vec + (band_w + 1)
        sub = torch.where(query[:, i_vec - 1] == target[:, j_vec - 1], match_score, mismatch_pen).to(torch.int32)
        e_cur = torch.maximum(H_d1[:, k_vec + 1] + gap_open, E_d1[:, k_vec + 1] + gap_ext).clamp(min=0)
        f_cur = torch.maximum(H_d1[:, k_vec - 1] + gap_open, F_d1[:, k_vec - 1] + gap_ext).clamp(min=0)
        h_cur = torch.maximum(torch.maximum(H_d2[:, k_vec] + sub, e_cur), f_cur).clamp(min=0)
        H_new = torch.zeros_like(H_d1); E_new = torch.zeros_like(E_d1); F_new = torch.zeros_like(F_d1)
        H_new[:, k_vec] = h_cur; E_new[:, k_vec] = e_cur; F_new[:, k_vec] = f_cur
        H_d2, H_d1, E_d1, F_d1 = H_d1, H_new, E_new, F_new
        key = (h_cur.to(torch.int64) << 32) | ((L + 1 - i_vec).unsqueeze(0) << 16) | (L + 1 - j_vec).unsqueeze(0)
        key = torch.where(h_cur > 0, key, torch.zeros_like(key))
        best_key = torch.maximum(best_key, key.max(dim=1).values)
    max_score = (best_key >> 32).to(torch.int32)
    pos_mask = max_score > 0
    best_i = torch.where(pos_mask, (L + 1 - ((best_key >> 16) & 0xFFFF)).to(torch.int32), torch.zeros_like(max_score))
    best_j = torch.where(pos_mask, (L + 1 - (best_key & 0xFFFF)).to(torch.int32), torch.zeros_like(max_score))
    return max_score, torch.stack([best_i, best_j], dim=-1)

def roofline_us(B, L, W):
    bytes_rw = 2.0 * B * L + 12.0 * B
    cells = B * (L * (2 * W + 1) - W * (W + 1))
    ops = cells * 12.0
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=12):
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
        from solution import smith_waterman_banded
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: B=0
    s0, p0 = smith_waterman_banded(
        torch.empty((0, 32), dtype=torch.uint8, device=dev),
        torch.empty((0, 32), dtype=torch.uint8, device=dev),
    )
    torch.npu.synchronize()
    if tuple(s0.shape) != (0,) or tuple(p0.shape) != (0, 2):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "edge_b0"})
        return

    # Edge 2: identical & all-mismatch & non-multiple of 64 batch (B=19)
    q_id = torch.zeros((1, 24), dtype=torch.uint8, device=dev)
    t_id = torch.zeros((1, 24), dtype=torch.uint8, device=dev)
    q_mm = torch.zeros((3, 24), dtype=torch.uint8, device=dev)
    t_mm = torch.ones((3, 24), dtype=torch.uint8, device=dev)
    q_19, t_19 = make_dna(19, 64, 999, dev)
    for ename, q, t, W in [("edge_ident", q_id, t_id, 8), ("edge_nomatch", q_mm, t_mm, 8), ("edge_b19_l64", q_19, t_19, 16)]:
        sr, pr = ref_eager(q, t, 2, -3, -5, -1, W)
        so, po = smith_waterman_banded(q, t, 2, -3, -5, -1, W)
        torch.npu.synchronize()
        if not (torch.equal(so, sr) and torch.equal(po, pr)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": ename})
            return

    cases = [
        ("dna_short_b512_l128_w32",   512,  128, 32),
        ("dna_med_b1024_l256_w32",   1024,  256, 32),
        ("dna_long_b512_l512_w32",    512,  512, 32),
        ("dna_wide_b1024_l256_w64",  1024,  256, 64),
        ("dna_xlarge_b256_l1024_w64", 256, 1024, 64),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, L, W) in enumerate(cases):
        q, t = make_dna(B, L, 2026 + idx, dev)
        sr, pr = ref_eager(q, t, 2, -3, -5, -1, W)
        so, po = smith_waterman_banded(q, t, 2, -3, -5, -1, W)
        torch.npu.synchronize()
        if not (torch.equal(so, sr) and torch.equal(po, pr)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "score_diff": (so - sr).abs().max().item(),
                "pos_mismatch": int((po != pr).any(dim=-1).sum().item()),
            })
            return
        t_op = bench_us(lambda: smith_waterman_banded(q, t, 2, -3, -5, -1, W), warmup=4, iters=12)
        t_eg = bench_us(lambda: ref_eager(q, t, 2, -3, -5, -1, W), warmup=1, iters=2)
        roof = roofline_us(B, L, W)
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
