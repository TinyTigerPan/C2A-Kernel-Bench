import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu
import torch.nn.functional as F

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
VEC_PEAK_FLOPS = 19.6e12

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
    banned = {"bmm", "einsum", "grid_sample", "interpolate", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention"}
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

def ref_eager(value, spatial_shapes, level_start_index, sampling_locations, attention_weights):
    B, S, M, C = value.shape
    _, Q, _, L, P, _ = sampling_locations.shape
    shapes = spatial_shapes.tolist()
    value_list = value.split([h * w for h, w in shapes], dim=1)
    sampling_grids = 2.0 * sampling_locations - 1.0
    out = torch.zeros((B * M, C, Q), dtype=value.dtype, device=value.device)
    for lid, (H_, W_) in enumerate(shapes):
        val_l = value_list[lid].flatten(2).transpose(1, 2).reshape(B * M, C, H_, W_)
        grid_l = sampling_grids[:, :, :, lid].transpose(1, 2).flatten(0, 1)
        samp_l = F.grid_sample(val_l, grid_l, mode="bilinear", padding_mode="zeros", align_corners=False)
        w_l = attention_weights[:, :, :, lid].transpose(1, 2).flatten(0, 1).unsqueeze(1)
        out = out + (samp_l * w_l).sum(dim=-1)
    return out.view(B, M, C, Q).permute(0, 3, 1, 2).contiguous()

def roofline_us(B, S, Q, M, L, P, C):
    val_elems = min(B * S * M * C, B * Q * M * L * P * 4 * C)
    bytes_rw = (val_elems + B * Q * M * L * P * 3 + B * Q * M * C) * 4.0
    flops = B * Q * M * L * P * (8.0 * C + 12.0)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=6, iters=18):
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
        from solution import deformable_attn_msda
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    # Edge 1: out-of-bounds sampling coords (-0.25..1.25) testing exact bilinear zero-padding
    torch.manual_seed(777)
    shapes_e = [(7, 9), (4, 5)]
    S_e = sum(h*w for h,w in shapes_e)
    ss_e = torch.tensor(shapes_e, dtype=torch.int64, device=dev)
    ls_e = torch.cat([ss_e.new_zeros((1,)), ss_e.prod(1).cumsum(0)[:-1]])
    v_e = torch.randn(1, S_e, 4, 32, dtype=torch.float32, device=dev)
    loc_e = torch.rand(1, 17, 4, 2, 4, 2, dtype=torch.float32, device=dev) * 1.5 - 0.25
    att_e = torch.softmax(torch.randn(1, 17, 4, 8, dtype=torch.float32, device=dev), dim=-1).view(1, 17, 4, 2, 4)
    ref_e = ref_eager(v_e, ss_e, ls_e, loc_e, att_e)
    got_e = deformable_attn_msda(v_e, ss_e, ls_e, loc_e, att_e)
    torch.npu.synchronize()
    if not torch.allclose(got_e, ref_e, atol=1e-4, rtol=1e-4):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "oob_bilinear",
            "max_diff": (got_e - ref_e).abs().max().item(),
        })
        return

    # Edge 2: Q=0
    got_z = deformable_attn_msda(v_e, ss_e, ls_e, loc_e[:, :0], att_e[:, :0])
    torch.npu.synchronize()
    if tuple(got_z.shape) != (1, 0, 4, 32):
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "failed_edge": "q0"})
        return

    cases = [
        ("detr_b2_q900_c32",       2, [(100,100),(50,50),(25,25),(13,13)],   900, 8, 4, 32),
        ("detr_enc_b1_q13294_c32", 1, [(100,100),(50,50),(25,25),(13,13)], 13294, 8, 4, 32),
        ("dino_b2_q10240_c64",     2, [(80,100),(40,50),(20,25),(10,13)],  10240, 8, 4, 64),
        ("bev_b4_q4096_c32",       4, [(64,64),(32,32),(16,16),(8,8)],      4096, 8, 4, 32),
        ("hd_enc_b1_q21504_c32",   1, [(128,128),(64,64),(32,32),(16,16)], 21504, 8, 4, 32),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, shapes, Q, M, P, C) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        L, S = len(shapes), sum(h*w for h,w in shapes)
        ss = torch.tensor(shapes, dtype=torch.int64, device=dev)
        ls = torch.cat([ss.new_zeros((1,)), ss.prod(1).cumsum(0)[:-1]])
        v = torch.randn(B, S, M, C, dtype=torch.float32, device=dev) * 0.5
        loc = torch.rand(B, Q, M, L, P, 2, dtype=torch.float32, device=dev)
        att = torch.softmax(torch.randn(B, Q, M, L*P, dtype=torch.float32, device=dev), dim=-1).view(B, Q, M, L, P)
        ref = ref_eager(v, ss, ls, loc, att)
        got = deformable_attn_msda(v, ss, ls, loc, att)
        torch.npu.synchronize()
        if not torch.allclose(got, ref, atol=1e-4, rtol=1e-4):
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name,
                "max_diff": (got - ref).abs().max().item(),
            })
            return
        t_op = bench_us(lambda: deformable_attn_msda(v, ss, ls, loc, att), warmup=6, iters=18)
        t_eg = bench_us(lambda: ref_eager(v, ss, ls, loc, att), warmup=4, iters=12)
        roof = roofline_us(B, S, Q, M, L, P, C)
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
