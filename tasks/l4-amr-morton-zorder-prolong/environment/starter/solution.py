import torch

def amr_morton_zorder_prolong(sorted_codes: torch.Tensor, coarse_u: torch.Tensor, query_coords: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
