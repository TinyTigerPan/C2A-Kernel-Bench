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
    banned = {"embedding", "gather", "grid_sample", "index_select", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "take"}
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

def make_resolutions(L=16, r_min=16, r_max=512, dev="npu:0"):
    b = math.exp((math.log(r_max) - math.log(r_min)) / max(1, L - 1))
    vals = [int(math.floor(r_min * (b ** l))) for l in range(L)]
    return torch.tensor(vals, dtype=torch.int32, device=dev)

def ref_eager(coords, embeddings, resolutions):
    N = coords.size(0)
    L = resolutions.size(0)
    F = embeddings.size(1)
    T_hash = embeddings.size(0) // L
    mask = T_hash - 1
    out = torch.empty((N, L, F), dtype=torch.float32, device=coords.device)
    for l in range(L):
        scale = float(resolutions[l].item() - 1)
        p = coords * scale
        fl = torch.floor(p)
        idx0 = fl.to(torch.int64)
        frac = p - fl
        tbl = embeddings[l * T_hash:(l + 1) * T_hash]
        acc = torch.zeros((N, F), dtype=torch.float32, device=coords.device)
        for c in range(8):
            dx, dy, dz = c & 1, (c >> 1) & 1, (c >> 2) & 1
            cx = (idx0[:, 0] + dx) & 0xFFFFFFFF
            cy = (idx0[:, 1] + dy) & 0xFFFFFFFF
            cz = (idx0[:, 2] + dz) & 0xFFFFFFFF
            h = ((cx ^ ((cy * 2654435761) & 0xFFFFFFFF) ^ ((cz * 805459861) & 0xFFFFFFFF)) & mask).to(torch.int64)
            wx = frac[:, 0] if dx else (1.0 - frac[:, 0])
            wy = frac[:, 1] if dy else (1.0 - frac[:, 1])
            wz = frac[:, 2] if dz else (1.0 - frac[:, 2])
            w = (wx * wy * wz).unsqueeze(-1)
            acc = acc + w * tbl[h]
        out[:, l, :] = acc
    return out.view(N, L * F)

def roofline_us(N, L, T_hash, F=2):
    bytes_rw = (N * 3 + N * L * F + min(N * L * 8, L * T_hash) * F) * 4.0
    flops = N * L * 56.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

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
        from solution import hashgrid_encode
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge cases: N=0, N=1, boundary corners 0.0 & 1.0
    for ename, N, T_hash in [("edge_n0", 0, 16384), ("edge_n1", 1, 16384), ("edge_corners_n17", 17, 16384)]:
        torch.manual_seed(101 + N)
        coords = torch.rand(N, 3, dtype=torch.float32, device=dev)
        if ename == "edge_corners_n17":
            coords[0] = torch.tensor([0.0, 0.0, 0.0], device=dev)
            coords[1] = torch.tensor([1.0, 1.0, 1.0], device=dev)
            coords[2] = torch.tensor([0.0, 1.0, 0.5], device=dev)
        emb = torch.randn(16 * T_hash, 2, dtype=torch.float32, device=dev) * 0.1
        res = make_resolutions(16, 16, 512, dev)
        got = hashgrid_encode(coords, emb, res)
        torch.npu.synchronize()
        if N > 0:
            ref = ref_eager(coords, emb, res)
            if not torch.allclose(got, ref, atol=1e-4, rtol=1e-4):
                write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                    "anti_cheat_msg": ac_msg, "failed_edge": ename,
                    "max_diff": (got - ref).abs().max().item(),
                })
                return

    cases = [
        ("nerf_n16k_t14",  16384,  16, 16384),
        ("nerf_n65k_t14",  65536,  16, 16384),
        ("nerf_n131k_t16", 131072, 16, 65536),
        ("nerf_n262k_t14", 262144, 16, 16384),
        ("nerf_n262k_t16", 262144, 16, 65536),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, N, L, T_hash) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        coords = torch.rand(N, 3, dtype=torch.float32, device=dev)
        emb = torch.randn(L * T_hash, 2, dtype=torch.float32, device=dev) * 0.1
        res = make_resolutions(L, 16, 512, dev)
        ref = ref_eager(coords, emb, res)
        got = hashgrid_encode(coords, emb, res)
        torch.npu.synchronize()
        if not torch.allclose(got, ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (got - ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: hashgrid_encode(coords, emb, res), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(coords, emb, res), warmup=2, iters=5)
        roof = roofline_us(N, L, T_hash)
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
    gm_sp, gm_hap, gm_op, gm_hr = round(gm(sps), 4), round(gm(haps), 2), round(gm(ops), 3), round(gm(hratios), 4)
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
