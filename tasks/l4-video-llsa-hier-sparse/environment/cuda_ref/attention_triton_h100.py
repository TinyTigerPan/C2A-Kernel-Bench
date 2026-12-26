"""Two-level sparse attention on contiguous Wan activations."""
import math

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _buffers(W, N1: tl.constexpr, N2: tl.constexpr, D: tl.constexpr):
    h = tl.program_id(1)
    heads = tl.num_programs(1)
    mid = heads * N1 * D
    top = heads * N2 * D
    padded_d = (D + 3) // 4 * 4
    route = W + mid
    context = route + heads * N1 * padded_d
    coarse = context + 2 * mid
    ids = (coarse + 3 * top).to(tl.pointer_type(tl.int32))
    return (W + h * N1 * D, route + h * N1 * padded_d,
            context + h * N1 * D, context + mid + h * N1 * D,
            coarse + h * N2 * D, coarse + top + h * N2 * D,
            coarse + 2 * top + h * N2 * D, ids + h * N2 * 8,
            ids + heads * N2 * 8 + h * N1 * 8)


@triton.jit
def _sum_four(values, ROWS: tl.constexpr, COLS: tl.constexpr):
    pairs = values.reshape(ROWS, 2, 2, COLS).permute(0, 1, 3, 2)
    even, odd = tl.split(pairs)
    a, c = tl.split(even.permute(0, 2, 1))
    b, d = tl.split(odd.permute(0, 2, 1))
    return a + b + c + d


@triton.jit
def video_llsa_pool(Q, K, V, W, N: tl.constexpr, N1: tl.constexpr,
                    N2: tl.constexpr, D: tl.constexpr, BC: tl.constexpr):
    group = tl.program_id(0) // ((D + BC - 1) // BC)
    channel = tl.program_id(0) % ((D + BC - 1) // BC)
    head = tl.program_id(1)
    kind = tl.program_id(2)
    q1, rk, k1, v1, q2, k2, v2, _, _ = _buffers(W, N1, N2, D)
    X = tl.where(kind == 0, Q, tl.where(kind == 1, K, V))
    ds = channel * BC + tl.arange(0, BC)
    lanes = tl.arange(0, 64)
    rows = group * 256 + (lanes // 4) * 16 + lanes % 4
    partial = tl.full((64, BC), 0., tl.float32)
    for i in tl.static_range(4):
        r = rows + 4 * i
        partial += tl.load(X + (head * N + r[:, None]) * D + ds[None, :],
                           (r[:, None] < N) & (ds[None, :] < D), 0).to(tl.float32)
    sums = _sum_four(partial, 16, BC)
    idx = group * 16 + tl.arange(0, 16)
    if N % 16 == 0:
        mean = sums * 0.0625
    else:
        count = tl.maximum(1, tl.minimum(16, N - idx * 16))
        mean = tl.div_rn(sums, count[:, None].to(tl.float32))

    # Recursively pool the valid means while they are still in registers.
    partial2 = _sum_four(mean.reshape(4, 4, BC).permute(1, 0, 2), 4, BC)
    sums2 = _sum_four(partial2, 1, BC).reshape(BC)
    count2 = tl.minimum(16, N1 - group * 16)
    mean2 = tl.div_rn(sums2, count2.to(tl.float32))
    upper = tl.where(kind == 0, q2, tl.where(kind == 1, k2, v2))
    tl.store(upper + group * D + ds, mean2, ds < D)
    off = idx[:, None] * D + ds[None, :]
    mask = (idx[:, None] < N1) & (ds[None, :] < D)
    if kind == 0:
        tl.store(q1 + off, mean, mask)
    else:
        tl.store(tl.where(kind == 1, k1, v1) + off, mean, mask)
        if kind == 1:
            # Pack four adjacent channels together across consecutive keys.
            r_off = (ds[None, :] // 4 * N1 + idx[:, None]) * 4 + ds[None, :] % 4
            tl.store(rk + r_off, mean, mask)


@triton.jit
def _best(scores, ids, valid):
    # Order by score first, then by inverse unsigned block ID. Canonicalize
    # signed zeros so equal scores compare equally in the bit representation.
    bits = tl.where(scores == 0., 0., scores).to(tl.uint32, bitcast=True)
    ordinal = bits ^ tl.where((bits >> 31) != 0, 0xffffffff, 0x80000000).to(tl.uint32)
    rank = (ordinal.to(tl.uint64) << 32) | (~ids.to(tl.uint32)).to(tl.uint64)
    rank = tl.where(valid, rank, 0)
    top = tl.sort(rank, descending=True)
    return (~top.to(tl.uint32)).to(tl.int32, bitcast=True)


@triton.jit
def video_llsa_parents(W, N1: tl.constexpr, N: tl.constexpr, D: tl.constexpr,
                       BD: tl.constexpr, BK: tl.constexpr):
    _, _, _, _, Q, K, _, P, _ = _buffers(W, N1, N, D)
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    ids = tl.arange(0, BK)
    ds = tl.arange(0, BD)
    q = tl.load(Q + rows[:, None] * D + ds[None, :],
                (rows[:, None] < N) & (ds[None, :] < D), 0)
    k = tl.load(K + ids[:, None] * D + ds[None, :],
                (ids[:, None] < N) & (ds[None, :] < D), 0)
    scores = tl.dot(q, k.T, input_precision="ieee")
    parents = _best(scores, ids[None, :], ids[None, :] < N)
    tl.store(P + rows[:, None] * 8 + ids[None, :], parents,
             (rows[:, None] < N) & (ids[None, :] < 8))


@triton.jit
def video_llsa_children(W, N1: tl.constexpr, N2: tl.constexpr,
                        D: tl.constexpr, BQ: tl.constexpr, BK: tl.constexpr):
    Q, K, _, _, _, _, _, P, F = _buffers(W, N1, N2, D)
    row = tl.program_id(0) * BQ
    rows = row + tl.arange(0, BQ)
    lane = tl.arange(0, BK)
    if N2 > 8:
        parent = tl.load(P + row // 16 * 8 + lane // 16)
        idx = parent * 16 + lane % 16
    else:
        idx = lane
    # Match the FP32 GEMV reduction order, including ties at the cutoff.
    ds = tl.arange(0, 4)
    partial = tl.full((BQ, BK, 4), 0., tl.float32)
    for i in tl.static_range((D + 3) // 4):
        d = 4 * i + ds
        q = tl.load(Q + rows[:, None] * D + d[None, :],
                    (rows[:, None] < N1) & (d[None, :] < D), 0.)
        k = tl.load(K + (i * N1 + idx[:, None]) * 4 + ds[None, :],
                    (idx[:, None] < N1) & (d[None, :] < D), 0.)
        partial = tl.fma(q[:, None, :], k[None, :, :], partial)
    even, odd = tl.split(partial.reshape(BQ, BK, 2, 2))
    p0, p2 = tl.split(even)
    p1, p3 = tl.split(odd)
    score = tl.inline_asm_elementwise(
        """{ .reg .f32 a, b;
             add.rn.f32 a, $1, $3;
             add.rn.f32 b, $2, $4;
             add.rn.f32 $0, a, b; }""",
        "=f,f,f,f,f", [p0, p1, p2, p3], dtype=tl.float32, is_pure=True, pack=1)
    fine = _best(score, idx[None, :], idx[None, :] < N1)
    tl.store(F + rows[:, None] * 8 + lane[None, :], fine,
             (rows[:, None] < N1) & (lane[None, :] < 8))


@triton.jit
def _scores(q, K, idx, ds, valid, D: tl.constexpr, SCALE: tl.constexpr):
    key = tl.load(K + idx[:, None] * D + ds[None, :],
                  valid[:, None] & (ds[None, :] < D), 0)
    scores = tl.dot(q, key.to(q.dtype).T) * SCALE
    return tl.where(valid[None, :], scores, -float("inf"))


@triton.jit
def _parts(x):
    hi = x.to(tl.bfloat16)
    lo = (x - hi.to(tl.float32)).to(tl.bfloat16)
    return hi, lo


@triton.jit
def _upper_scores(q, K, idx, ds, valid, D: tl.constexpr, SCALE: tl.constexpr):
    key = tl.load(K + idx[:, None] * D + ds[None, :],
                  valid[:, None] & (ds[None, :] < D), 0)
    hi, lo = _parts(key)
    s = tl.dot(q, hi.T, tl.dot(q, lo.T)) * SCALE
    return tl.where(valid[None, :], s, -float("inf"))


@triton.jit
def _upper_values(p, V, idx, ds, valid, acc, D: tl.constexpr):
    val = tl.load(V + idx[:, None] * D + ds[None, :],
                  valid[:, None] & (ds[None, :] < D), 0)
    ph, pl = _parts(p)
    vh, vl = _parts(val)
    acc = tl.dot(pl, vh, acc)
    acc = tl.dot(ph, vl, acc)
    return tl.dot(ph, vh, acc)


@triton.jit
def video_llsa_context(Q, W, Low, Out, Stats, N: tl.constexpr, N1: tl.constexpr, N2: tl.constexpr,
                       D: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr,
                       BM: tl.constexpr, BC: tl.constexpr, BQ: tl.constexpr):
    row = tl.program_id(0) * BQ
    h = tl.program_id(1)
    ds = tl.arange(0, BD)
    tokens = row + tl.arange(0, BQ)
    off = (h * N + tokens[:, None]) * D + ds[None, :]
    mask = (tokens[:, None] < N) & (ds[None, :] < D)
    q = tl.load(Q + off, mask, 0)
    _, _, k1, v1, _, k2, v2, parents, _ = _buffers(W, N1, N2, D)
    mlane = tl.arange(0, BM)
    if N2 > 8:
        parent = tl.load(parents + row // 256 * 8 + mlane // 16)
        mi = parent * 16 + mlane % 16
    else:
        mi = mlane
    mv = mi < N1
    ci = tl.arange(0, BC)
    cv = ci < N2
    sm = _upper_scores(q, k1, mi, ds, mv, D, SCALE)
    sc = _upper_scores(q, k2, ci, ds, cv, D, SCALE)
    m = tl.maximum(tl.max(sm, 1), tl.max(sc, 1))
    pm = tl.exp2(sm - m[:, None]) * tl.minimum(16, tl.maximum(N - 16 * mi, 0))[None, :]
    pc = tl.exp2(sc - m[:, None]) * tl.minimum(256, tl.maximum(N - 256 * ci, 0))[None, :]
    den = tl.sum(pm, 1) + tl.sum(pc, 1)
    acc = tl.full((BQ, BD), 0., tl.float32)
    acc = _upper_values(pm / den[:, None], v1, mi, ds, mv, acc, D)
    ctx = _upper_values(pc / den[:, None], v2, ci, ds, cv, acc, D)
    for tile in range(1, (N2 + BC - 1) // BC):
        idx = tile * BC + tl.arange(0, BC)
        valid = idx < N2
        score = _upper_scores(q, k2, idx, ds, valid, D, SCALE)
        new_m = tl.maximum(m, tl.max(score, 1))
        mass = den * tl.exp2(m - new_m)
        count = tl.minimum(256, tl.maximum(0, N - 256 * idx))
        p = tl.exp2(score - new_m[:, None]) * count[None, :]
        den = mass + tl.sum(p, 1)
        ctx = _upper_values(p / den[:, None], v2, idx, ds, valid,
                            ctx * (mass / den)[:, None], D)
        m = new_m

    # The raw-token pass can nearly cancel the upper contribution. Preserve
    # all 32 bits until the final sum, using the output for the high half.
    bits = ctx.to(tl.uint32, bitcast=True)
    tl.store(Out.to(tl.pointer_type(tl.uint16)) + off, bits >> 16, mask)
    tl.store(Low.to(tl.pointer_type(tl.uint16)) + off, bits.to(tl.uint16), mask)
    tl.store(Stats + h * N + tokens, m + tl.log2(den), tokens < N)


@triton.jit
def video_llsa_fine_attention(Q, K, V, W, Low, Out, Stats, N: tl.constexpr, N1: tl.constexpr,
                              N2: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
                              SCALE: tl.constexpr, BF: tl.constexpr):
    row = tl.program_id(0)
    h = tl.program_id(1)
    ds = tl.arange(0, BD)
    tokens = row * 16 + tl.arange(0, 16)
    off = (h * N + tokens[:, None]) * D + ds[None, :]
    mask = (tokens[:, None] < N) & (ds[None, :] < D)
    q = tl.load(Q + off, mask, 0)
    _, _, _, _, _, _, _, _, fine = _buffers(W, N1, N2, D)
    flane = tl.arange(0, BF)
    if N1 > 8:
        block = tl.load(fine + row * 8 + flane // 16)
        fi = block * 16 + flane % 16
    else:
        fi = flane
    fv = fi < N
    if N % 16 == 0 and N1 > 8:
        fv = tl.full((BF,), True, tl.int1)
    sf = _scores(q, K + h * N * D, fi, ds, fv, D, SCALE)
    # Combine the upper partition function with the raw-token mass.
    logz = tl.load(Stats + h * N + tokens, tokens < N, 0.)
    m = tl.maximum(tl.max(sf, 1), logz)
    pf = tl.exp2(sf - m[:, None])
    upper_mass = tl.exp2(logz - m)
    den = tl.sum(pf, 1) + upper_mass
    hi, lo = _parts(pf / den[:, None])
    vals = tl.load(V + (h * N + fi[:, None]) * D + ds[None, :],
                   fv[:, None] & (ds[None, :] < D), 0)
    raw = tl.dot(hi, vals, tl.dot(lo, vals))

    high = tl.load(Out.to(tl.pointer_type(tl.uint16)) + off, mask, 0).to(tl.uint32)
    low = tl.load(Low.to(tl.pointer_type(tl.uint16)) + off, mask, 0).to(tl.uint32)
    upper = ((high << 16) | low).to(tl.float32, bitcast=True)
    tl.store(Out + off, raw + upper * (upper_mass / den)[:, None], mask)



def _bind(kernel, grid, args, **options):
    return kernel.warmup(*args, grid=grid, **options)[grid]


def _compile(q, k, v, work, low, out, stats, h, n, d, n1, n2):
    bd = max(16, triton.next_power_of_2(d))
    bf = min(128, max(16, triton.next_power_of_2(n)))
    bm = min(128, max(16, triton.next_power_of_2(n1)))
    bc = min(64, max(16, triton.next_power_of_2(n2)))
    scale = math.log2(math.e) / math.sqrt(d)
    pool = _bind(video_llsa_pool, (n2 * triton.cdiv(d, 16), h, 3),
                 (q, k, v, work, n, n1, n2, d, 16), num_warps=8)
    parents = None
    if n2 > 8:
        parents = _bind(video_llsa_parents, (triton.cdiv(n2, 16), h, 1),
                        (work, n1, n2, d, bd, max(16, triton.next_power_of_2(n2))))
    children = None
    if n1 > 8:
        bq = 2 if n1 >= 128 else 1
        children = _bind(video_llsa_children, (triton.cdiv(n1, bq), h, 1),
                         (work, n1, n2, d, bq, bm))
    context = _bind(video_llsa_context, (triton.cdiv(n, 64), h, 1),
                    (q, work, low, out, stats, n, n1, n2, d, bd, scale, bm, bc, 64),
                    num_stages=1)
    fine = _bind(video_llsa_fine_attention, (n1, h, 1),
                 (q, k, v, work, low, out, stats, n, n1, n2, d, bd, scale, bf),
                 num_stages=1)
    return pool, parents, children, context, fine


# Cache only device functions and their launch dimensions.
_launchers = {}


def forward(q, k, v):
    """Map contiguous BF16 [batch, heads, tokens, channels] to the same layout."""
    if q.numel() == 0:
        return torch.empty_like(q)
    if not q.is_cuda:
        return _torch_forward(q, k, v)

    b, heads, n, d = q.shape
    h = b * heads
    n1 = triton.cdiv(n, 16)
    n2 = triton.cdiv(n1, 16)
    padded_d = triton.cdiv(d, 4) * 4
    work_size = h * (n1 * (3 * d + padded_d) + 3 * n2 * d + 8 * (n1 + n2))
    work = torch.empty(work_size, dtype=torch.float32, device=q.device)
    low = torch.empty_like(q)
    stats = torch.empty((h, n), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q)
    # Pointer alignment participates in Triton's load/store vectorization.
    key = (q.device, q.dtype, h, n, d, q.data_ptr() % 16, k.data_ptr() % 16,
           v.data_ptr() % 16)
    plan = _launchers.get(key)
    if plan is None:
        with torch.cuda.device(q.device):
            plan = _compile(q, k, v, work, low, out, stats, h, n, d, n1, n2)
        _launchers[key] = plan
    pool, parents, children, context, fine = plan
    stream = torch.cuda.current_stream(q.device).cuda_stream
    pool(q, k, v, work, stream=stream)
    if parents is not None:
        parents(work, stream=stream)
    if children is not None:
        children(work, stream=stream)
    context(q, work, low, out, stats, stream=stream)
    fine(q, k, v, work, low, out, stats, stream=stream)
    return out


# Retain the supplied PyTorch path for CPU callers.
BLOCK = 16
TOPK = 8


def pool(x):
    length = x.shape[-2]
    padded = F.pad(x, (0, 0, 0, -length % BLOCK))
    sums = padded.unflatten(-2, (-1, BLOCK)).sum(-2)
    counts = (length - torch.arange(0, length, BLOCK, device=x.device)).clamp(max=BLOCK)
    return sums / counts[:, None]


def children(ids):
    offsets = torch.arange(BLOCK, device=ids.device)
    return (ids[..., None] * BLOCK + offsets).flatten(-2)


def _torch_forward(q, k, v):
    """Inputs and output: contiguous BF16 [batch, heads, tokens, head_dim]."""
    batch, heads, length, dim = q.shape
    q, k, v = [x.flatten(0, 1).float() for x in (q, k, v)]
    q1, k1, v1 = map(pool, (q, k, v))
    q2, k2, v2 = map(pool, (q1, k1, v1))
    coarse = q2 @ k2.transpose(-1, -2)
    parents = coarse.argsort(descending=True, stable=True)[..., :TOPK]
    rows = torch.arange(batch * heads, device=q.device)[:, None, None]
    qblocks = F.pad(q, (0, 0, 0, -length % BLOCK)).unflatten(-2, (-1, BLOCK))
    output = torch.empty_like(qblocks)
    # Limit scratch memory while batching queries, heads and candidate keys.
    for start in range(0, q1.shape[1], 16):
        block = torch.arange(start, min(start + 16, q1.shape[1]), device=q.device)
        mids = children(parents[:, block // BLOCK]).sort().values
        mid_valid = mids < k1.shape[1]
        mid_index = mids.clamp(max=k1.shape[1] - 1)
        mid_k = k1[rows, mid_index]
        scores = (q1[:, block, None, :] @ mid_k.transpose(-1, -2)).squeeze(-2)
        order = scores.masked_fill(~mid_valid, -torch.inf).argsort(descending=True, stable=True)
        fine = children(mids.gather(-1, order[..., :TOPK]))
        fine_index = fine.clamp(max=length - 1)
        shape = (batch * heads, len(block), -1, dim)
        keys = torch.cat((k[rows, fine_index], mid_k, k2[:, None].expand(shape)), -2)
        vals = torch.cat((v[rows, fine_index], v1[rows, mid_index], v2[:, None].expand(shape)), -2)
        upper = torch.arange(k2.shape[1], device=q.device)
        weights = torch.cat((
            (fine < length).float(),
            (length - mids * BLOCK).clamp(0, BLOCK),
            (length - upper * BLOCK**2).clamp(0, BLOCK**2).expand(*fine.shape[:-1], -1),
        ), -1)
        logits = (qblocks[:, block] @ keys.transpose(-1, -2)) / math.sqrt(dim)
        probs = (logits + weights.log().unsqueeze(-2)).softmax(-1)
        output[:, block] = probs @ vals
    return output.flatten(1, 2)[:, :length].reshape(batch, heads, length, dim).to(torch.bfloat16).contiguous()
