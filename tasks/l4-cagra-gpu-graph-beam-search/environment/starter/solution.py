import torch

def cagra_graph_beam_search(
    queries: torch.Tensor,
    dataset: torch.Tensor,
    graph: torch.Tensor,
    seeds: torch.Tensor,
    topk: int,
    beam_w: int,
    max_iters: int,
):
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
