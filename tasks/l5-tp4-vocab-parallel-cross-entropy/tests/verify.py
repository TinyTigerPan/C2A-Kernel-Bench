import sys as _c2a_sys, os as _c2a_os
if _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)) not in _c2a_sys.path:
    _c2a_sys.path.insert(0, _c2a_os.path.dirname(_c2a_os.path.abspath(__file__)))
import ast
import glob
import json
import math
import os
import sys
import time
import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, "/workspace")
HBM_PEAK_BPS = 1.6e12
HCCS_PEAK_BPS = 196.0e9
MASTER_PORT = "29821"


def write_result(reward_num: dict, details: dict):
    os.makedirs("/logs/verifier", exist_ok=True)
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
    banned = {"CrossEntropyLoss", "NLLLoss", "amax", "cross_entropy", "exp", "exp2", "exp_", "expm1", "gather", "log", "log10", "log1p", "log2", "log_", "log_softmax", "logsumexp", "max", "nll_loss", "npu_add_rms_norm", "npu_add_rms_norm_cast", "npu_apply_adam_w", "npu_cross_entropy_loss", "npu_dynamic_quant", "npu_flash_attention", "npu_fused_attention_score", "npu_fused_infer_attention_score", "npu_grouped_matmul", "npu_moe_compute_expert_tokens", "npu_moe_gating_top_k", "npu_mrope", "npu_quantize", "npu_rms_norm", "npu_rotary_mul", "npu_softmax_cross_entropy_with_logits", "npu_swiglu", "scaled_dot_product_attention", "softmax", "sum", "take_along_dim"}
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


def ref_eager(vocab_logits, targets, ignore_index=-100, group=None):
    M, V_local = vocab_logits.shape
    dev = vocab_logits.device
    if M == 0:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    rank = dist.get_rank(group)
    vocab_start = rank * V_local
    vocab_end = vocab_start + V_local

    logits_f32 = vocab_logits.float()
    global_max = logits_f32.max(dim=-1).values
    dist.all_reduce(global_max, op=dist.ReduceOp.MAX, group=group)

    in_range = (targets != ignore_index) & (targets >= vocab_start) & (targets < vocab_end)
    local_idx = torch.where(in_range, targets - vocab_start, torch.zeros_like(targets))
    gathered = logits_f32.gather(1, local_idx.unsqueeze(1)).squeeze(1)
    target_logit = torch.where(in_range, gathered, torch.zeros_like(gathered))
    dist.all_reduce(target_logit, op=dist.ReduceOp.SUM, group=group)

    sum_exp = torch.exp(logits_f32 - global_max.unsqueeze(1)).sum(dim=-1)
    dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=group)

    loss = (global_max - target_logit) + torch.log(sum_exp)
    loss = torch.where(targets == ignore_index, torch.zeros_like(loss), loss)
    return loss


def roofline_us(M, V_local, world=4):
    hbm_bytes = (M * V_local * 2.0) + (M * 8.0) + (M * 4.0)
    comm_bytes = 3.0 * 2.0 * ((world - 1.0) / world) * (M * 4.0)
    return max(comm_bytes / HCCS_PEAK_BPS, hbm_bytes / HBM_PEAK_BPS) * 1e6


def check_output(out, ref, M, dev, logits, logits_orig, targets, targets_orig):
    if not isinstance(out, torch.Tensor):
        return False, float("inf"), "output is not a torch.Tensor"
    if out.shape != (M,):
        return False, float("inf"), f"bad shape {tuple(out.shape)} != ({M},)"
    if out.dtype != torch.float32:
        return False, float("inf"), f"bad dtype {out.dtype} != torch.float32"
    if out.device != dev:
        return False, float("inf"), f"bad device {out.device} != {dev}"
    if not torch.equal(logits, logits_orig):
        return False, float("inf"), "vocab_logits input was mutated"
    if not torch.equal(targets, targets_orig):
        return False, float("inf"), "targets input was mutated"
    if M == 0:
        return (out.numel() == 0), 0.0, "ok"
    if not torch.isfinite(out).all().item():
        return False, float("inf"), "non-finite values in output"
    max_diff = float((out - ref).abs().max().item())
    if not torch.allclose(out, ref, atol=2e-4, rtol=2e-4):
        return False, max_diff, f"allclose failed max_diff={max_diff:.3e}"
    return True, max_diff, "ok"


def verify_worker(rank, world, ac_msg):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = MASTER_PORT
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=world)
    dev = torch.device(f"npu:{rank}")

    try:
        import _c2a_anticheat as _c2a_ac
        _c2a_ac.install_runtime_hooks()
        from solution import tp4_vocab_parallel_cross_entropy
        _c2a_ac.reset_call_count()
    except Exception as e:
        if rank == 0:
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "error": f"import failed: {e}"},
            )
        dist.destroy_process_group()
        return

    edge_specs = [
        ("edge_m0", 0, 1024, -100, 0.0, "normal", None),
        ("edge_m1", 1, 1024, -100, 0.0, "rank2_single", None),
        ("edge_all_ignore", 32, 2048, -100, 0.0, "all_ignore", None),
        ("edge_mixed_ignore_all_ranks", 64, 2048, -1, 0.0, "mixed_all_ranks", dist.group.WORLD),
        ("edge_unaligned_v1003", 37, 1003, -100, 0.0, "mixed_all_ranks", None),
        ("edge_shift_pos50", 32, 4096, -100, 50.0, "mixed_all_ranks", None),
        ("edge_shift_neg50", 32, 4096, -100, -50.0, "mixed_all_ranks", None),
    ]

    for eidx, (ename, M, V_local, ignore_idx, shift, mode, grp) in enumerate(edge_specs):
        torch.manual_seed(9000 + eidx * 10 + rank)
        logits = (
            torch.randn((M, V_local), dtype=torch.float32, device=dev) * 2.0 + shift
        ).to(torch.bfloat16)
        if M == 0:
            targets = torch.empty((0,), dtype=torch.int64, device=dev)
        elif mode == "rank2_single":
            targets = torch.tensor([2 * V_local + 17], dtype=torch.int64, device=dev)
        elif mode == "all_ignore":
            targets = torch.full((M,), ignore_idx, dtype=torch.int64, device=dev)
        elif mode == "mixed_all_ranks":
            base = torch.arange(M, dtype=torch.int64, device=dev)
            rank_assign = base % world
            offset = (base * 131 + 7) % V_local
            targets = rank_assign * V_local + offset
            targets[::5] = ignore_idx
        else:
            gen = torch.Generator()
            gen.manual_seed(19000 + eidx * 10)
            targets = torch.randint(0, world * V_local, (M,), dtype=torch.int64, generator=gen).to(dev)
        if M > 0:
            dist.broadcast(targets, src=0, group=grp)

        ref = ref_eager(logits.clone(), targets.clone(), ignore_index=ignore_idx, group=grp)
        torch.npu.synchronize()

        logits_orig = logits.clone()
        targets_orig = targets.clone()
        err_msg = ""
        try:
            out = tp4_vocab_parallel_cross_entropy(
                logits, targets, ignore_index=ignore_idx, group=grp
            )
            torch.npu.synchronize()
            ok, max_diff, err_msg = check_output(
                out, ref, M, dev, logits, logits_orig, targets, targets_orig
            )
            if ok and mode == "all_ignore" and M > 0:
                if float(out.abs().max().item()) != 0.0:
                    ok = False
                    err_msg = "all_ignore output not identically zero"
        except Exception as e:
            ok = False
            max_diff = float("inf")
            err_msg = f"exception: {e}"

        ok_t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=dev)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        if ok_t.item() != 1:
            if rank == 0:
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {
                        "anti_cheat_msg": ac_msg,
                        "failed_edge": ename,
                        "detail": err_msg,
                        "max_diff": max_diff,
                    },
                )
            dist.destroy_process_group()
            return

    h100_base = json.load(open("/tests/h100_baseline.json"))["cases"]
    cases = [
        ("ce_m16_v32k",   16,  8192),
        ("ce_m128_v32k",  128, 8192),
        ("ce_m256_v64k",  256, 16384),
        ("ce_m512_v128k", 512, 32064),
        ("ce_m256_v152k", 256, 38016),
    ]

    per_case, sps, haps, ops, hratios = [], [], [], [], []
    for idx, (name, M, V_local) in enumerate(cases):
        torch.manual_seed(12000 + idx * 10 + rank)
        logits = (torch.randn((M, V_local), dtype=torch.float32, device=dev) * 2.0).to(
            torch.bfloat16
        )
        gen = torch.Generator()
        gen.manual_seed(22000 + idx * 10)
        targets = torch.randint(0, world * V_local, (M,), dtype=torch.int64, generator=gen).to(dev)
        targets[::17] = -100
        dist.broadcast(targets, src=0)

        ref = ref_eager(logits.clone(), targets.clone(), ignore_index=-100)
        torch.npu.synchronize()

        logits_orig = logits.clone()
        targets_orig = targets.clone()
        err_msg = ""
        try:
            out = tp4_vocab_parallel_cross_entropy(logits, targets, ignore_index=-100)
            torch.npu.synchronize()
            ok, max_diff, err_msg = check_output(
                out, ref, M, dev, logits, logits_orig, targets, targets_orig
            )
        except Exception as e:
            ok = False
            max_diff = float("inf")
            err_msg = f"exception: {e}"

        ok_t = torch.tensor([1 if ok else 0], dtype=torch.int32, device=dev)
        diff_t = torch.tensor(
            [max_diff if math.isfinite(max_diff) else 1e9], dtype=torch.float32, device=dev
        )
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        dist.all_reduce(diff_t, op=dist.ReduceOp.MAX)
        if ok_t.item() != 1:
            if rank == 0:
                write_result(
                    {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                    {
                        "anti_cheat_msg": ac_msg,
                        "failed_case": name,
                        "detail": err_msg,
                        "max_diff": float(diff_t.item()),
                    },
                )
            dist.destroy_process_group()
            return

        def bench(fn, warmup=6, iters=25):
            for _ in range(warmup):
                fn()
            torch.npu.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.npu.synchronize()
            return (time.perf_counter() - t0) / iters * 1e6

        t_op = bench(lambda: tp4_vocab_parallel_cross_entropy(logits, targets, ignore_index=-100))
        t_eg = bench(lambda: ref_eager(logits, targets, ignore_index=-100))
        t_op_t = torch.tensor([t_op], dtype=torch.float32, device=dev)
        t_eg_t = torch.tensor([t_eg], dtype=torch.float32, device=dev)
        dist.all_reduce(t_op_t, op=dist.ReduceOp.MAX)
        dist.all_reduce(t_eg_t, op=dist.ReduceOp.MAX)

        if rank == 0:
            t_op_m = float(t_op_t.item())
            t_eg_m = float(t_eg_t.item())
            roof = roofline_us(M, V_local, world)
            sp = t_eg_m / t_op_m
            hap = min(100.0, roof / t_op_m * 100.0)
            h100_us = h100_base[name]["h100_2gpu_nccl_us"]
            h100_eg_us = h100_base[name]["h100_2gpu_eager_us"]
            h_ratio = h100_us / t_op_m
            sps.append(sp)
            haps.append(hap)
            ops.append(t_op_m)
            hratios.append(h_ratio)
            per_case.append(
                {
                    "name": name,
                    "M": M,
                    "V_local": V_local,
                    "max_diff": round(float(diff_t.item()), 8),
                    "ascend_op_us": round(t_op_m, 3),
                    "ascend_eager_us": round(t_eg_m, 3),
                    "roofline_us": round(roof, 3),
                    "hap_pct": round(hap, 2),
                    "speedup_vs_eager": round(sp, 3),
                    "h100_2gpu_nccl_us": h100_us,
                    "h100_2gpu_eager_us": h100_eg_us,
                    "h100_over_ascend": round(h_ratio, 3),
                }
            )

    if rank == 0:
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
        write_result(
            {
                "reward": gm_sp,
                "correctness": 1.0,
                "anti_cheat_pass": 1.0,
                "geomean_speedup_vs_eager": gm_sp,
                "geomean_hap_pct": gm_hap,
                "ascend_geomean_us": gm_op,
                "geomean_h100_over_ascend": gm_hr,
            },
            {"anti_cheat_msg": ac_msg, "per_case": per_case},
        )
    dist.destroy_process_group()


def main():
    ac_ok, ac_msg = check_anti_cheat()
    if not ac_ok:
        write_result(
            {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 0.0},
            {"anti_cheat_msg": ac_msg},
        )
        return
    try:
        mp.spawn(verify_worker, args=(4, ac_msg), nprocs=4, join=True)
    except Exception as e:
        if not os.path.exists("/logs/verifier/reward.json"):
            write_result(
                {"reward": 0.0, "correctness": 0.0, "anti_cheat_pass": 1.0},
                {"anti_cheat_msg": ac_msg, "spawn_error": str(e)},
            )


if __name__ == "__main__":
    main()
