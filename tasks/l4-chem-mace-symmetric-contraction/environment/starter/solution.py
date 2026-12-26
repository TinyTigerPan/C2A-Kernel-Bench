import torch

def mace_symmetric_contraction(
    node_feats: torch.Tensor,
    node_species: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    w1: torch.Tensor,
    cg3_idx: torch.Tensor,
    cg3_path: torch.Tensor,
    cg3_val: torch.Tensor,
    cg2_idx: torch.Tensor,
    cg2_path: torch.Tensor,
    cg2_val: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
