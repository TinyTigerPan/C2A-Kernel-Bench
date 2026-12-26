import torch

def marching_tetrahedra_extract(
    verts: torch.Tensor,
    sdf: torch.Tensor,
    tets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
