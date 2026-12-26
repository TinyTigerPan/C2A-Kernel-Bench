import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12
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
    banned = {"bmm", "einsum", "exp", "gather", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax", "topk"}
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

def make_inputs(B, H, S, D, dev, seed=42):
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    k = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    v = (torch.randn(B, H, S, D, generator=g) * 0.5).to(dev, torch.bfloat16).contiguous()
    return q, k, v, D ** -0.5

def ref_eager(q, k, v, keep_blocks, sm_scale):
    B, H, S, D = q.shape
    NB = S // 64
    kk = min(keep_blocks, NB)
    qf, kf, vf = q.float(), k.float(), v.float()
    qm = qf.view(B, H, NB, 64, D).mean(dim=3)
    km = kf.view(B, H, NB, 64, D).mean(dim=3)
    b_sc = torch.matmul(qm, km.transpose(-1, -2)) * sm_scale
    sel = torch.argsort(b_sc, dim=-1, descending=True, stable=True)[..., :kk].contiguous()
    kb = kf.view(B, H, NB, 64, D)
    vb = vf.view(B, H, NB, 64, D)
    sel_exp = sel.view(B, H, NB * kk, 1, 1).expand(-1, -1, -1, 64, D)
    k_sel = torch.gather(kb, 2, sel_exp).view(B, H, NB, kk * 64, D)
    v_sel = torch.gather(vb, 2, sel_exp).view(B, H, NB, kk * 64, D)
    q_blk = qf.view(B, H, NB, 64, D)
    scores = torch.matmul(q_blk, k_sel.transpose(-1, -2)) * sm_scale
    p = torch.softmax(scores, dim=-1)
    return torch.matmul(p, v_sel).view(B, H, S, D).to(torch.bfloat16)

def roofline_us(B, H, S, D, kk):
    NB = S // 64
    k_eff = min(kk, NB)
    bytes_rw = 4.0 * B * H * S * D * 2.0
    cube_flops = 4.0 * B * H * S * (k_eff * 64.0) * D + 2.0 * B * H * NB * NB * D
    vec_flops = 8.0 * B * H * S * (k_eff * 64.0) + 4.0 * B * H * S * D
    return max(bytes_rw / HBM_PEAK_BPS, cube_flops / CUBE_PEAK_FLOPS, vec_flops / VEC_PEAK_FLOPS) * 1e6

def check_output(out, ref, max_tol=2e-2, mean_tol=2e-3):
    if not isinstance(out, torch.Tensor):
        return False, {"error": f"expected Tensor, got {type(out).__name__}"}
    if out.shape != ref.shape:
        return False, {"error": f"shape mismatch {tuple(out.shape)} != {tuple(ref.shape)}"}
    if out.dtype != torch.bfloat16:
        return False, {"error": f"dtype mismatch {out.dtype} != torch.bfloat16"}
    if out.device != ref.device:
        return False, {"error": f"device mismatch {out.device} != {ref.device}"}
    if not torch.isfinite(out).all().item():
        return False, {"error": "non-finite values detected in output"}
    diff = (out.float() - ref.float()).abs()
    mx, me = diff.max().item(), diff.mean().item()
    if mx > max_tol or me > mean_tol:
        return False, {"max": mx, "mean": me}
    return True, {"max": mx, "mean": me}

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
        from solution import sparge_block_sparse_video_attn
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    for ename, B, H, S, D, kk in [
        ("edge_dense_all_blocks", 1, 2, 128,  64, 2),
        ("edge_top1_block",       1, 1, 256, 128, 1),
        ("edge_keep_gt_nb",       1, 1, 128,  64, 4),
    ]:
        q, k, v, sc = make_inputs(B, H, S, D, dev, seed=77)
        ref = ref_eager(q, k, v, kk, sc)
        out = sparge_block_sparse_video_attn(q, k, v, kk, sc)
        torch.npu.synchronize()
        ok, info = check_output(out, ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, **info,
            })
            return

    # Edge tie-break 1: all scores tied (zeros), distinct V per block -> must pick smaller block index 0
    qt = torch.zeros((1, 2, 256, 64), dtype=torch.bfloat16, device=dev)
    kt = torch.zeros((1, 2, 256, 64), dtype=torch.bfloat16, device=dev)
    vt = torch.empty((1, 2, 256, 64), dtype=torch.bfloat16, device=dev)
    for bi in range(4):
        vt[:, :, bi * 64:(bi + 1) * 64, :] = float(bi)
    reft = ref_eager(qt, kt, vt, 1, 64 ** -0.5)
    outt = sparge_block_sparse_video_attn(qt, kt, vt, 1, 64 ** -0.5)
    torch.npu.synchronize()
    okt, infot = check_output(outt, reft)
    if not okt:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_all_tied_zero_qk_k1", **infot,
        })
        return

    # Edge tie-break 2: block 3 highest, blocks 0/1/2 tied at cutoff -> must pick blocks [3, 0]
    qt2 = torch.ones((1, 2, 256, 64), dtype=torch.bfloat16, device=dev)
    kt2 = torch.zeros((1, 2, 256, 64), dtype=torch.bfloat16, device=dev)
    kt2[:, :, 192:, :] = 1.0
    reft2 = ref_eager(qt2, kt2, vt, 2, 64 ** -0.5)
    outt2 = sparge_block_sparse_video_attn(qt2, kt2, vt, 2, 64 ** -0.5)
    torch.npu.synchronize()
    okt2, infot2 = check_output(outt2, reft2)
    if not okt2:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
            "anti_cheat_msg": ac_msg, "failed_edge": "edge_partial_tie_boundary_k2", **infot2,
        })
        return

    cases = [
        ("video_b1_h8_s512_d64_k4",   1, 8,  512,  64, 4),
        ("video_b1_h8_s1024_d64_k4",  1, 8, 1024,  64, 4),
        ("video_b1_h8_s1024_d128_k8", 1, 8, 1024, 128, 8),
        ("video_b2_h8_s1024_d128_k4", 2, 8, 1024, 128, 4),
        ("video_b1_h8_s2048_d128_k8", 1, 8, 2048, 128, 8),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for name, B, H, S, D, kk in cases:
        q, k, v, sc = make_inputs(B, H, S, D, dev, seed=42)
        ref = ref_eager(q, k, v, kk, sc)
        out = sparge_block_sparse_video_attn(q, k, v, kk, sc)
        torch.npu.synchronize()
        ok, info = check_output(out, ref)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, **info,
            })
            return
        t_op = bench_us(lambda: sparge_block_sparse_video_attn(q, k, v, kk, sc), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(q, k, v, kk, sc), warmup=2, iters=6)
        roof = roofline_us(B, H, S, D, kk)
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
