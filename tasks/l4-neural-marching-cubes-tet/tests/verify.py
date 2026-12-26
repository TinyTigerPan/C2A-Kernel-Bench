import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

MT_NUM_TRIS = torch.tensor([0, 1, 1, 2, 1, 2, 2, 1, 1, 2, 2, 1, 2, 1, 1, 0], dtype=torch.int32)
MT_TRI_TABLE = torch.tensor([
    [-1, -1, -1, -1, -1, -1], [ 1,  0,  2, -1, -1, -1],
    [ 4,  0,  3, -1, -1, -1], [ 1,  4,  2,  1,  3,  4],
    [ 3,  1,  5, -1, -1, -1], [ 2,  3,  0,  2,  5,  3],
    [ 1,  4,  0,  1,  5,  4], [ 4,  2,  5, -1, -1, -1],
    [ 4,  5,  2, -1, -1, -1], [ 4,  1,  0,  4,  5,  1],
    [ 3,  2,  0,  3,  5,  2], [ 1,  3,  5, -1, -1, -1],
    [ 4,  1,  2,  4,  3,  1], [ 3,  0,  4, -1, -1, -1],
    [ 2,  0,  1, -1, -1, -1], [-1, -1, -1, -1, -1, -1],
], dtype=torch.long)
MT_EDGE_V0 = torch.tensor([0, 0, 0, 1, 1, 2], dtype=torch.long)
MT_EDGE_V1 = torch.tensor([1, 2, 3, 2, 3, 3], dtype=torch.long)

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
    banned = {"gather", "index_select", "nonzero", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "unique", "where"}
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

def make_tet_grid(G, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n1 = G + 1
    lin = torch.linspace(-1.0, 1.0, n1, dtype=torch.float32)
    gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
    verts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3) + 0.01 * torch.randn((n1**3, 3), generator=g)
    r = torch.sqrt((verts * verts).sum(dim=-1))
    sdf = (r - 0.65) + 0.18 * torch.sin(4.0 * verts[:, 0]) * torch.cos(4.0 * verts[:, 1]) * torch.sin(4.0 * verts[:, 2])
    sdf = torch.where(sdf.abs() < 1e-4, torch.full_like(sdf, 1e-3), sdf)
    ix = torch.arange(G, dtype=torch.int32)
    cx, cy, cz = torch.meshgrid(ix, ix, ix, indexing="ij")
    cx, cy, cz = cx.reshape(-1), cy.reshape(-1), cz.reshape(-1)
    def vid(dx, dy, dz): return (cx + dx) * (n1 * n1) + (cy + dy) * n1 + (cz + dz)
    v000, v100, v010, v110 = vid(0,0,0), vid(1,0,0), vid(0,1,0), vid(1,1,0)
    v001, v101, v011, v111 = vid(0,0,1), vid(1,0,1), vid(0,1,1), vid(1,1,1)
    tets = torch.cat([
        torch.stack([v000, v100, v110, v111], dim=-1),
        torch.stack([v000, v100, v111, v101], dim=-1),
        torch.stack([v000, v101, v111, v001], dim=-1),
        torch.stack([v000, v010, v111, v110], dim=-1),
        torch.stack([v000, v010, v011, v111], dim=-1),
        torch.stack([v000, v001, v111, v011], dim=-1),
    ], dim=0).contiguous()
    return verts.to(dev).contiguous(), sdf.to(dev).contiguous(), tets.to(dev).contiguous()

def ref_eager(verts, sdf, tets):
    T = tets.shape[0]
    if T == 0:
        return torch.empty((0, 2, 3, 3), dtype=torch.float32, device=verts.device), torch.empty((0,), dtype=torch.int32, device=verts.device)
    tl = tets.long()
    s = sdf[tl]
    p = verts[tl]
    occ = (s > 0).long()
    code = occ[:, 0] | (occ[:, 1] << 1) | (occ[:, 2] << 2) | (occ[:, 3] << 3)
    num_t = MT_NUM_TRIS.to(verts.device)[code]
    tri_tab = MT_TRI_TABLE.to(verts.device)[code]
    valid = tri_tab >= 0
    eidx = tri_tab.clamp(min=0)
    e0 = MT_EDGE_V0.to(verts.device)[eidx]
    e1 = MT_EDGE_V1.to(verts.device)[eidx]
    row = torch.arange(T, device=verts.device).unsqueeze(1)
    sa = s[row, e0].abs().unsqueeze(-1)
    sb = s[row, e1].abs().unsqueeze(-1)
    interp = (sb * p[row, e0] + sa * p[row, e1]) / (sa + sb).clamp(min=1e-12)
    interp = torch.where(valid.unsqueeze(-1), interp, torch.zeros_like(interp))
    return interp.view(T, 2, 3, 3), num_t

def roofline_us(V, T):
    bytes_rw = (V * 4.0 + T * 23.0) * 4.0
    flops = T * 64.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=4, iters=15):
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
        from solution import marching_tetrahedra_extract
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: T = 0
    tv0, tc0 = marching_tetrahedra_extract(
        torch.zeros((4, 3), dtype=torch.float32, device=dev),
        torch.ones((4,), dtype=torch.float32, device=dev),
        torch.empty((0, 4), dtype=torch.int32, device=dev),
    )
    torch.npu.synchronize()
    if tuple(tv0.shape) != (0, 2, 3, 3) or tuple(tc0.shape) != (0,):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "edge_t0"})
        return

    # Edge 2: all 16 codes 0..15 explicitly
    g = torch.Generator(device="cpu").manual_seed(777)
    v16 = torch.randn((64, 3), generator=g, dtype=torch.float32)
    s16 = torch.empty((64,), dtype=torch.float32)
    t16 = torch.arange(64, dtype=torch.int32).view(16, 4)
    for code in range(16):
        for bit in range(4):
            mag = 0.2 + 0.17 * bit + 0.03 * code
            s16[code * 4 + bit] = mag if ((code >> bit) & 1) else -mag
    v16, s16, t16 = v16.to(dev), s16.to(dev), t16.to(dev)
    tv_r, tc_r = ref_eager(v16, s16, t16)
    tv_o, tc_o = marching_tetrahedra_extract(v16, s16, t16)
    torch.npu.synchronize()
    if not (torch.equal(tc_o, tc_r) and torch.allclose(tv_o, tv_r, atol=1e-4, rtol=1e-4)):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_all16_codes",
            "max_err": (tv_o - tv_r).abs().max().item(),
        })
        return

    cases = [
        ("dmtet_grid22_64k",  22),
        ("dmtet_grid28_131k", 28),
        ("dmtet_grid36_280k", 36),
        ("dmtet_grid32_196k", 32),
        ("dmtet_grid44_511k", 44),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, G) in enumerate(cases):
        inp = make_tet_grid(G, 2026 + idx, dev)
        tv_r, tc_r = ref_eager(*inp)
        tv_o, tc_o = marching_tetrahedra_extract(*inp)
        torch.npu.synchronize()
        if not (torch.equal(tc_o, tc_r) and torch.allclose(tv_o, tv_r, atol=1e-4, rtol=1e-4)):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_err": (tv_o - tv_r).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: marching_tetrahedra_extract(*inp), warmup=4, iters=15)
        t_eg = bench_us(lambda: ref_eager(*inp), warmup=3, iters=10)
        roof = roofline_us(inp[0].shape[0], inp[2].shape[0])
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
