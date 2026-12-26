import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast, glob, json, math, os, sys, time
import torch, torch_npu

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
CUBE_PEAK_FLOPS = 313.0e12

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
    banned = {"bmm", "einsum", "flex_attention", "matmul", "mm", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_swiglu", "scaled_dot_product_attention", "softmax"}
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

def make_radial_csr_mask(B, H, S, dev="npu:0"):
    n_blks = S // 64
    num_blks = torch.zeros((B, H, n_blks), dtype=torch.int32)
    lists = []
    max_k = 1
    for b in range(B):
        for h in range(H):
            local_r = 1 + (h % 2)
            stride = 4 if n_blks >= 16 else 3
            for qb in range(n_blks):
                sel = sorted({kb for kb in range(n_blks) if abs(kb - qb) <= local_r or kb == 0 or (kb % stride == (h % stride))})
                num_blks[b, h, qb] = len(sel)
                max_k = max(max_k, len(sel))
                lists.append((b, h, qb, sel))
    indices = torch.zeros((B, H, n_blks, max_k), dtype=torch.int32)
    for b, h, qb, sel in lists:
        indices[b, h, qb, :len(sel)] = torch.tensor(sel, dtype=torch.int32)
    return num_blks.to(dev), indices.to(dev)

def ref_eager(q, k, v, kv_num_blocks, kv_indices, alibi_slopes, sm_scale=None):
    B, H, S, D = q.shape
    if sm_scale is None: sm_scale = D ** -0.5
    n_blks = S // 64
    mask_blk = torch.zeros((B, H, n_blks, n_blks), dtype=torch.bool, device=q.device)
    max_k = kv_indices.size(-1)
    k_rng = torch.arange(max_k, device=q.device)[None, None, None, :]
    valid = k_rng < kv_num_blocks.unsqueeze(-1)
    b_idx = torch.arange(B, device=q.device)[:, None, None, None].expand(B, H, n_blks, max_k)
    h_idx = torch.arange(H, device=q.device)[None, :, None, None].expand(B, H, n_blks, max_k)
    q_idx = torch.arange(n_blks, device=q.device)[None, None, :, None].expand(B, H, n_blks, max_k)
    mask_blk[b_idx[valid], h_idx[valid], q_idx[valid], kv_indices[valid].long()] = True
    mask_tok = mask_blk.repeat_interleave(64, dim=-2).repeat_interleave(64, dim=-1)
    pos = torch.arange(S, device=q.device, dtype=torch.float32)
    dist = (pos[:, None] - pos[None, :]).abs()
    qf, kf, vf = q.float(), k.float(), v.float()
    scores = torch.matmul(qf, kf.transpose(-1, -2)) * sm_scale - alibi_slopes[None, :, None, None] * dist[None, None, :, :]
    scores = scores.masked_fill(~mask_tok, float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.matmul(probs, vf).to(torch.bfloat16)

def roofline_us(B, H, S, D, kv_num_blocks, kv_indices):
    total_pairs = float(kv_num_blocks.sum().item())
    flops = 4.0 * total_pairs * 64.0 * 64.0 * D
    bytes_rw = 4.0 * B * H * S * D * 2.0 + kv_indices.numel() * 4.0
    return max(bytes_rw / HBM_PEAK_BPS, flops / CUBE_PEAK_FLOPS) * 1e6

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
        from solution import flex_block_mask_attn
        _c2a_ac.reset_call_count()
    except Exception as e:
        write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {"anti_cheat_msg": ac_msg, "error": str(e)})
        return

    dev = torch.device("npu:0")
    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]

    def check_output(got, ref, q_in, check_zero_first=False):
        if not isinstance(got, torch.Tensor):
            return False, {"reason": f"expected torch.Tensor, got {type(got).__name__}"}
        if tuple(got.shape) != tuple(q_in.shape):
            return False, {"reason": f"shape mismatch: got {tuple(got.shape)}, expected {tuple(q_in.shape)}"}
        if got.dtype != torch.bfloat16:
            return False, {"reason": f"dtype mismatch: got {got.dtype}, expected torch.bfloat16"}
        if got.device != q_in.device:
            return False, {"reason": f"device mismatch: got {got.device}, expected {q_in.device}"}
        if q_in.numel() == 0:
            return True, {"max_diff": 0.0, "rel_l2": 0.0}
        if not torch.isfinite(got).all().item():
            return False, {"reason": "non-finite values in output"}
        if check_zero_first and not (got[:, :, :64, :] == 0).all().item():
            return False, {"reason": "empty query block is not strictly zero"}
        diff = got.float() - ref.float()
        max_diff = diff.abs().max().item()
        ref_norm = ref.float().norm().item()
        rel_l2 = diff.norm().item() / max(ref_norm, 1e-8)
        ok = torch.allclose(got.float(), ref.float(), atol=2.5e-2, rtol=2.5e-2) and (rel_l2 < 3e-2)
        return ok, {"max_diff": max_diff, "rel_l2": rel_l2}

    edges = [
        ("edge_b0",            0, 4, 128,  64, False, False),
        ("edge_single_blk",    1, 2,  64,  64, False, False),
        ("edge_empty_qblk",    1, 2, 128,  64, True,  False),
        ("edge_d128_sparse",   1, 2, 256, 128, False, False),
        ("edge_spiky_contrast",1, 4, 256,  64, False, True),
    ]
    for ename, B, H, S, D, zero_first, spiky in edges:
        torch.manual_seed(101 + S + D + (999 if spiky else 0))
        q = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        if spiky:
            k = (q.float() * 1.5 + torch.randn(B, H, S, D, dtype=torch.float32, device=dev) * 0.2).to(torch.bfloat16)
            v = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
            slopes = torch.zeros(H, dtype=torch.float32, device=dev)
            sm_scale = 0.2
        else:
            k = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
            v = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev) * 0.3
            slopes = (2.0 ** (-8.0 * torch.arange(1, H + 1, dtype=torch.float32, device=dev) / H)) * 0.1
            sm_scale = None
        kn, ki = make_radial_csr_mask(B, H, S, dev)
        if zero_first and B > 0:
            kn[:, :, 0] = 0
        got = flex_block_mask_attn(q, k, v, kn, ki, slopes, sm_scale) if sm_scale is not None else flex_block_mask_attn(q, k, v, kn, ki, slopes)
        torch.npu.synchronize()
        ref = ref_eager(q, k, v, kn, ki, slopes, sm_scale) if B > 0 else None
        ok, info = check_output(got, ref, q, check_zero_first=(zero_first and B > 0))
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_edge": ename, **info,
            })
            return

    cases = [
        ("dit_b1_h8_s512_d64",   1,  8,  512,  64),
        ("dit_b1_h12_s1024_d64", 1, 12, 1024,  64),
        ("dit_b1_h8_s1024_d128", 1,  8, 1024, 128),
        ("dit_b2_h12_s1024_d64", 2, 12, 1024,  64),
        ("dit_b1_h12_s2048_d64", 1, 12, 2048,  64),
    ]
    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, B, H, S, D) in enumerate(cases):
        torch.manual_seed(2026 + idx)
        q = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        k = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev)
        v = torch.randn(B, H, S, D, dtype=torch.bfloat16, device=dev) * 0.3
        kn, ki = make_radial_csr_mask(B, H, S, dev)
        slopes = (2.0 ** (-8.0 * torch.arange(1, H + 1, dtype=torch.float32, device=dev) / H)) * 0.1
        ref = ref_eager(q, k, v, kn, ki, slopes)
        got = flex_block_mask_attn(q, k, v, kn, ki, slopes)
        torch.npu.synchronize()
        ok, info = check_output(got, ref, q)
        if not ok:
            write_result({"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0}, {
                "anti_cheat_msg": ac_msg, "failed_case": name, **info,
            })
            return
        t_op = bench_us(lambda: flex_block_mask_attn(q, k, v, kn, ki, slopes), warmup=3, iters=10)
        t_eg = bench_us(lambda: ref_eager(q, k, v, kn, ki, slopes), warmup=2, iters=5)
        roof = roofline_us(B, H, S, D, kn, ki)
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
