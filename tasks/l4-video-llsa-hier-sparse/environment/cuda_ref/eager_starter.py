"""Starter for two-level, non-causal log-linear sparse attention."""
import math

import torch
import torch.nn.functional as F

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


def forward(q, k, v):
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
