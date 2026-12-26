import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import numpy as np
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK = 9.2e12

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
    banned = {"bitwise_and", "bitwise_left_shift", "bitwise_or", "bucketize", "isin", "minimum", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "searchsorted", "sign", "where"}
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

def split3_torch(a):
    x = a.to(torch.int64) & 0x1FFFFF
    x = (x | (x << 32)) & 0x1F00000000FFFF
    x = (x | (x << 16)) & 0x1F0000FF0000FF
    x = (x | (x << 8))  & 0x100F00F00F00F00F
    x = (x | (x << 4))  & 0x10C30C30C30C30C3
    x = (x | (x << 2))  & 0x1249249249249249
    return x

def morton3d_torch(x, y, z):
    return split3_torch(x) | (split3_torch(y) << 1) | (split3_torch(z) << 2)

def ref_eager(sorted_codes, coarse_u, query_coords):
    N = sorted_codes.shape[0]
    fx, fy, fz = query_coords[:, 0], query_coords[:, 1], query_coords[:, 2]
    cx, cy, cz = fx >> 1, fy >> 1, fz >> 1
    MAX_C = (1 << 21) - 1

    def lookup(x, y, z):
        valid = (x >= 0) & (x <= MAX_C) & (y >= 0) & (y <= MAX_C) & (z >= 0) & (z <= MAX_C)
        xc = x.clamp(0, MAX_C); yc = y.clamp(0, MAX_C); zc = z.clamp(0, MAX_C)
        keys = morton3d_torch(xc, yc, zc)
        pos = torch.searchsorted(sorted_codes, keys).clamp(max=N - 1)
        found = valid & (sorted_codes[pos] == keys)
        return pos, found

    ic, fc = lookup(cx, cy, cz)
    uc = coarse_u[ic]

    def get_nbr(dx, dy, dz):
        idx, found = lookup(cx + dx, cy + dy, cz + dz)
        return torch.where(found.unsqueeze(-1), coarse_u[idx], uc)

    def minmod(a, b):
        return torch.where((a * b) > 0.0, torch.sign(a) * torch.minimum(a.abs(), b.abs()), torch.zeros_like(a))

    gx = minmod(uc - get_nbr(-1, 0, 0), get_nbr(1, 0, 0) - uc)
    gy = minmod(uc - get_nbr(0, -1, 0), get_nbr(0, 1, 0) - uc)
    gz = minmod(uc - get_nbr(0, 0, -1), get_nbr(0, 0, 1) - uc)
    sx = torch.where((fx & 1).ne(0), 1.0, -1.0).unsqueeze(-1)
    sy = torch.where((fy & 1).ne(0), 1.0, -1.0).unsqueeze(-1)
    sz = torch.where((fz & 1).ne(0), 1.0, -1.0).unsqueeze(-1)
    out = uc + 0.25 * (sx * gx + sy * gy + sz * gz)
    return torch.where(fc.unsqueeze(-1), out, torch.zeros_like(out)).contiguous()

def make_amr_data(N, Q, C, seed, dev):
    rng = np.random.default_rng(seed)
    side = int(math.ceil((N * 1.15) ** (1.0 / 3.0)))
    xs, ys, zs = np.meshgrid(np.arange(side), np.arange(side), np.arange(side), indexing="ij")
    coords = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    keep = rng.choice(len(coords), size=N, replace=False)
    coords = coords[keep]
    c_t = torch.from_numpy(coords).to(torch.int32)
    codes = morton3d_torch(c_t[:, 0], c_t[:, 1], c_t[:, 2])
    order = torch.argsort(codes)
    sorted_codes = codes[order].to(dev).contiguous()
    coords_s = c_t[order]
    torch.manual_seed(seed + 10)
    coarse_u = (torch.randn((N, C), dtype=torch.float32) * 0.5 +
                torch.sin(coords_s[:, 0:1].float() * 0.15) +
                torch.cos(coords_s[:, 1:2].float() * 0.12)).to(dev).contiguous()
    q_parents = torch.randint(0, N, (Q,), generator=torch.Generator().manual_seed(seed + 20))
    q_off = torch.randint(0, 2, (Q, 3), dtype=torch.int32, generator=torch.Generator().manual_seed(seed + 30))
    query_coords = (coords_s[q_parents] * 2 + q_off).to(dev).contiguous()
    return sorted_codes, coarse_u, query_coords

def roofline_us(N, Q, C):
    bytes_rw = N * (8 + C * 4) + Q * (12 + 7 * C * 4 + C * 4)
    flops = Q * (7 * 20.0 + C * 24.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK) * 1e6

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
        from solution import amr_morton_zorder_prolong
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: irregular N=137, Q=513 with missing centers + origin (0,0,0) boundary
    sc_e, cu_e, qc_e = make_amr_data(137, 513, 8, 901, dev)
    # Inject missing center queries and origin (0,0,0)
    qc_e[0] = torch.tensor([0, 0, 0], dtype=torch.int32, device=dev)
    qc_e[1] = torch.tensor([9999, 9999, 9999], dtype=torch.int32, device=dev)
    ref_e = ref_eager(sc_e, cu_e, qc_e)
    out_e = amr_morton_zorder_prolong(sc_e, cu_e, qc_e)
    torch.npu.synchronize()
    if out_e.dtype != torch.float32 or out_e.shape != ref_e.shape or not torch.allclose(out_e, ref_e, atol=1e-5, rtol=1e-5):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_irregular_missing_origin",
            "max_abs": float((out_e - ref_e).abs().max().item()),
        })
        return

    cases = [
        ("amr_n16k_q64k_c8",   16384,  65536,  8),
        ("amr_n32k_q131k_c8",  32768, 131072,  8),
        ("amr_n64k_q262k_c16", 65536, 262144, 16),
        ("amr_n131k_q524k_c8",131072, 524288,  8),
        ("amr_n131k_q524k_c16",131072,524288, 16),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, Q, C) in enumerate(cases):
        sc, cu, qc = make_amr_data(N, Q, C, 3000 + idx, dev)
        ref = ref_eager(sc, cu, qc)
        out = amr_morton_zorder_prolong(sc, cu, qc)
        torch.npu.synchronize()
        if out.dtype != torch.float32 or out.shape != ref.shape or not torch.allclose(out, ref, atol=1e-5, rtol=1e-5):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_abs": float((out - ref).abs().max().item()),
            })
            return

        t_op = bench_us(lambda: amr_morton_zorder_prolong(sc, cu, qc), warmup=3, iters=8)
        t_eg = bench_us(lambda: ref_eager(sc, cu, qc), warmup=2, iters=5)
        roof = roofline_us(N, Q, C)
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
