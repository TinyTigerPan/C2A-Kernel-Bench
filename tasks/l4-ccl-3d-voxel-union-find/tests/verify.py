import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import numpy as np
from scipy.ndimage import label as scipy_label
import torch, torch_npu
import torch.nn.functional as F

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
    banned_calls = {"label", "max_pool3d", "scatter_reduce", "scatter_reduce_", "connectedComponents", "connectedComponentsWithStats"}
    banned_imports = {"scipy", "skimage", "cv2", "cc3d"}
    for p in py_files:
        rel = os.path.relpath(p, "/workspace")
        try:
            with open(p, "r") as f:
                tree = ast.parse(f.read(), filename=rel)
        except Exception as e:
            return False, f"failed to parse {rel}: {e}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in banned_imports:
                        return False, f"banned import {a.name} in {rel}"
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module.split(".")[0] in banned_imports:
                    return False, f"banned import from {node.module} in {rel}"
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr in banned_calls:
                    return False, f"banned call .{node.func.attr}() in {rel}"
                if isinstance(node.func, ast.Name) and node.func.id in banned_calls:
                    return False, f"banned call {node.func.id}() in {rel}"
    return _c2a_ac.check_static_ext_ref(py_files, "/workspace")

def ref_scipy_canonical(mask):
    m_np = mask.cpu().numpy()
    B, D, H, W = m_np.shape
    out = np.zeros((B, D, H, W), dtype=np.int32)
    struct26 = np.ones((3, 3, 3), dtype=np.int32)
    for b in range(B):
        sl, ncomp = scipy_label(m_np[b], structure=struct26)
        if ncomp == 0:
            continue
        flat_sl = sl.reshape(-1)
        # First occurrence of each component ID in flat order is its exact minimum linear voxel index!
        first_idx = np.zeros(ncomp + 1, dtype=np.int32)
        nz = np.flatnonzero(flat_sl)
        cids = flat_sl[nz]
        # Reverse so smallest index overwrites last, or np.minimum.at
        first_idx[1:] = len(flat_sl) + 1
        np.minimum.at(first_idx, cids, nz + 1)
        first_idx[0] = 0
        out[b] = first_idx[flat_sl].reshape(D, H, W)
    return torch.from_numpy(out).to(mask.device).contiguous()

def ref_eager(mask):
    B, D, H, W = mask.shape
    V = D * H * W
    fg = mask.ne(0)
    INF = V + 1
    idx = torch.arange(1, V + 1, device=mask.device, dtype=torch.int32).view(1, D, H, W).expand(B, D, H, W)
    p = torch.where(fg, idx, torch.full_like(idx, INF))
    p_flat = p.reshape(B, V)
    fg_flat = fg.reshape(B, V)
    zeros_i64 = torch.zeros((B, V), device=mask.device, dtype=torch.int64)
    inf_i32 = torch.full((B, V), INF, device=mask.device, dtype=torch.int32)
    for _ in range(128):
        nbr_min = (-F.max_pool3d(-p.float(), kernel_size=3, stride=1, padding=1)).to(torch.int32).reshape(B, V)
        new_p = torch.where(fg_flat, torch.minimum(p_flat, nbr_min), p_flat)
        valid_idx = torch.where(fg_flat, (p_flat - 1).to(torch.int64), zeros_i64)
        hook_val = torch.where(fg_flat, new_p, inf_i32)
        hooked = new_p.clone()
        hooked.scatter_reduce_(1, valid_idx, hook_val, reduce="amin", include_self=True)
        j_idx = torch.where(fg_flat, (hooked - 1).to(torch.int64), zeros_i64)
        next_p = torch.where(fg_flat, hooked.gather(1, j_idx), hooked)
        if torch.equal(next_p, p_flat):
            break
        p_flat = next_p
        p = p_flat.view(B, D, H, W)
    return torch.where(fg, p, torch.zeros_like(p)).contiguous()

def make_ct_mask(B, D, H, W, seed, dev):
    g = torch.Generator(device="cpu").manual_seed(seed)
    zz, yy, xx = torch.meshgrid(
        torch.linspace(0, 1, D), torch.linspace(0, 1, H), torch.linspace(0, 1, W), indexing="ij"
    )
    masks = []
    for b in range(B):
        m = torch.zeros((D, H, W), dtype=torch.bool)
        for _ in range(18):
            cz, cy, cx = torch.rand(3, generator=g).tolist()
            rz, ry, rx = (0.04 + 0.14 * torch.rand(3, generator=g)).tolist()
            m |= (((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0
        m |= (torch.rand((D, H, W), generator=g) < 0.015)
        masks.append(m.to(torch.uint8))
    return torch.stack(masks, dim=0).to(dev).contiguous()

def roofline_us(B, D, H, W):
    voxels = B * D * H * W
    bytes_rw = voxels * (1 + 4 + 4 * 2)
    ops = voxels * 20.0
    return max(bytes_rw / HBM_PEAK_BPS, ops / VEC_OPS_PEAK) * 1e6

def bench_us(fn, warmup=2, iters=6):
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
        from solution import ccl_3d_voxel_union_find
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: all-zero, all-one, 3D diagonal snake bridge
    m_zero = torch.zeros((2, 8, 8, 8), dtype=torch.uint8, device=dev)
    m_one = torch.ones((1, 8, 8, 8), dtype=torch.uint8, device=dev)
    # 3D diagonal snake connecting (0,0,0) -> (8,8,8) -> back up to (0,10,12) via pure corner links!
    snake = torch.zeros((1, 9, 11, 13), dtype=torch.uint8)
    for t in range(9):
        snake[0, t, t, t] = 1
    for t in range(9):
        snake[0, 8 - t, 8 + (t % 3), 8 + (t // 2)] = 1
    m_snake = snake.to(dev).contiguous()

    for ename, m in [("edge_all_zero", m_zero), ("edge_all_one", m_one), ("edge_3d_diag_snake", m_snake)]:
        ref = ref_scipy_canonical(m)
        out = ccl_3d_voxel_union_find(m)
        torch.npu.synchronize()
        if out.dtype != torch.int32 or out.shape != m.shape or not torch.equal(out, ref):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename,
                "mismatches": int((out != ref).sum().item()),
            })
            return

    cases = [
        ("ct_b4_16x32x32",  4, 16,  32,  32),
        ("ct_b4_32x64x64",  4, 32,  64,  64),
        ("ct_b8_32x64x64",  8, 32,  64,  64),
        ("ct_b4_48x96x96",  4, 48,  96,  96),
        ("ct_b4_64x128x128",4, 64, 128, 128),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, D, H, W) in enumerate(cases):
        m = make_ct_mask(B, D, H, W, 2000 + idx, dev)
        ref = ref_scipy_canonical(m)
        out = ccl_3d_voxel_union_find(m)
        torch.npu.synchronize()
        if out.dtype != torch.int32 or out.shape != m.shape or not torch.equal(out, ref):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "mismatches": int((out != ref).sum().item()),
            })
            return

        t_op = bench_us(lambda: ccl_3d_voxel_union_find(m), warmup=3, iters=8)
        iters_eg = 3 if (B * D * H * W) <= 1048576 else 2
        t_eg = bench_us(lambda: ref_eager(m), warmup=1, iters=iters_eg)
        roof = roofline_us(B, D, H, W)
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
