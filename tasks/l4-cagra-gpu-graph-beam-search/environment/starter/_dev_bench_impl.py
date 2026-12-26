import math, time, sys
import torch, torch_npu
sys.path.insert(0, "/workspace")
from solution import cagra_graph_beam_search

HBM_PEAK_BPS = 1.6e12
VEC_FP32_PEAK_FLOPS = 9.2e12

def ref_cagra(queries, dataset, graph, seeds, topk, beam_w, max_iters):
    Q, D = queries.shape
    N = dataset.shape[0]
    dev = queries.device
    visited = torch.zeros((Q, N), dtype=torch.bool, device=dev)
    f_id = torch.full((Q, beam_w), -1, dtype=torch.int32, device=dev)
    f_dist = torch.full((Q, beam_w), float("inf"), dtype=torch.float32, device=dev)
    f_exp = torch.ones((Q, beam_w), dtype=torch.bool, device=dev)
    ar_q = torch.arange(Q, device=dev)

    for s in range(beam_w):
        sv = seeds[:, s].long()
        ok = (seeds[:, s] >= 0) & (seeds[:, s] < N) & (~visited[ar_q, sv.clamp(0, N - 1)])
        visited[ar_q, sv.clamp(0, N - 1)] |= ok
        vecs = dataset[sv.clamp(0, N - 1)]
        dists = ((queries - vecs) ** 2).sum(dim=-1)
        f_id[:, s] = torch.where(ok, seeds[:, s], torch.full_like(seeds[:, s], -1))
        f_dist[:, s] = torch.where(ok, dists, torch.full_like(dists, float("inf")))
        f_exp[:, s] = ~ok

    o1 = torch.argsort(f_id, dim=-1, stable=True)
    f_id = f_id.gather(1, o1); f_dist = f_dist.gather(1, o1); f_exp = f_exp.gather(1, o1)
    o2 = torch.argsort(f_dist, dim=-1, stable=True)
    f_id = f_id.gather(1, o2); f_dist = f_dist.gather(1, o2); f_exp = f_exp.gather(1, o2)

    deg = graph.shape[1]
    for _ in range(max_iters):
        unexp = ~f_exp
        has_unexp = unexp.any(dim=-1)
        if not has_unexp.any():
            break
        pos = unexp.int().argmax(dim=-1)
        u = f_id[ar_q, pos]
        f_exp[ar_q, pos] = True
        nbrs = graph[u.clamp(0, N - 1).long()]
        cand_id = torch.full((Q, deg), -1, dtype=torch.int32, device=dev)
        cand_dist = torch.full((Q, deg), float("inf"), dtype=torch.float32, device=dev)
        cand_exp = torch.ones((Q, deg), dtype=torch.bool, device=dev)
        for e in range(deg):
            nv = nbrs[:, e].long()
            ok = has_unexp & (nbrs[:, e] >= 0) & (nbrs[:, e] < N) & (~visited[ar_q, nv.clamp(0, N - 1)])
            visited[ar_q, nv.clamp(0, N - 1)] |= ok
            vecs = dataset[nv.clamp(0, N - 1)]
            dval = ((queries - vecs) ** 2).sum(dim=-1)
            cand_id[:, e] = torch.where(ok, nbrs[:, e], torch.full_like(nbrs[:, e], -1))
            cand_dist[:, e] = torch.where(ok, dval, torch.full_like(dval, float("inf")))
            cand_exp[:, e] = ~ok
        all_id = torch.cat([f_id, cand_id], dim=1)
        all_dist = torch.cat([f_dist, cand_dist], dim=1)
        all_exp = torch.cat([f_exp, cand_exp], dim=1)
        o1 = torch.argsort(all_id, dim=-1, stable=True)
        all_id = all_id.gather(1, o1); all_dist = all_dist.gather(1, o1); all_exp = all_exp.gather(1, o1)
        o2 = torch.argsort(all_dist, dim=-1, stable=True)
        all_id = all_id.gather(1, o2); all_dist = all_dist.gather(1, o2); all_exp = all_exp.gather(1, o2)
        f_id = all_id[:, :beam_w]; f_dist = all_dist[:, :beam_w]; f_exp = all_exp[:, :beam_w]
    return f_id[:, :topk].contiguous(), f_dist[:, :topk].contiguous()

def roofline_us(Q, D, deg, topk, beam_w, max_iters):
    n_evals = Q * (beam_w + max_iters * deg)
    bytes_rw = (Q * D + n_evals * D + Q * max_iters * deg + Q * beam_w + Q * topk * 2) * 4
    flops = n_evals * (3.0 * D)
    return max(bytes_rw / HBM_PEAK_BPS, flops / VEC_FP32_PEAK_FLOPS) * 1e6

def bench_us(fn, warmup=3, iters=10):
    for _ in range(warmup): fn()
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters): fn()
    torch.npu.synchronize()
    return (time.perf_counter() - t0) / iters * 1e6

def main():
    dev = torch.device("npu:0")
    cases = [
        ("cagra_q128_n4096_d64_deg16",   128,  4096,  64, 16, 16, 32,  8),
        ("cagra_q256_n8192_d128_deg16",  256,  8192, 128, 16, 16, 32, 10),
        ("cagra_q512_n16384_d128_deg32", 512, 16384, 128, 32, 16, 32, 12),
    ]
    sps, haps = [], []
    for i, (name, Q, N, D, deg, topk, bw, iters) in enumerate(cases):
        torch.manual_seed(4200 + i)
        queries = torch.randn(Q, D, dtype=torch.float32, device=dev)
        dataset = torch.randn(N, D, dtype=torch.float32, device=dev)
        graph = torch.randint(0, N, (N, deg), dtype=torch.int32, device=dev)
        seeds = torch.randint(0, N, (Q, bw), dtype=torch.int32, device=dev)
        r_ids, r_dst = ref_cagra(queries, dataset, graph, seeds, topk, bw, iters)
        g_ids, g_dst = cagra_graph_beam_search(queries, dataset, graph, seeds, topk, bw, iters)
        torch.npu.synchronize()
        id_ok = torch.equal(g_ids, r_ids)
        err = (g_dst - r_dst).abs().max().item()
        ok = id_ok and err < 1e-3
        t_op = bench_us(lambda: cagra_graph_beam_search(queries, dataset, graph, seeds, topk, bw, iters), 3, 10)
        t_eg = bench_us(lambda: ref_cagra(queries, dataset, graph, seeds, topk, bw, iters), 1, 3)
        roof = roofline_us(Q, D, deg, topk, bw, iters)
        sp = t_eg / t_op
        hap = min(100.0, roof / t_op * 100.0)
        sps.append(sp); haps.append(hap)
        print(f"[DEV] {name:30s} | ok={ok} (err={err:.2e}) | op={t_op:8.1f}us eager={t_eg:9.1f}us | {sp:6.2f}x | HAP={hap:5.2f}% (roof={roof:.1f}us)")
    print(f"[DEV] Geomean speedup={math.exp(sum(math.log(x) for x in sps)/len(sps)):.3f}x | Geomean HAP={math.exp(sum(math.log(max(x,1e-6)) for x in haps)/len(haps)):.2f}%")

if __name__ == "__main__":
    main()
