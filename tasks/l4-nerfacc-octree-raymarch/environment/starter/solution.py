import torch

def nerfacc_octree_raymarch(
    rays_o: torch.Tensor,
    rays_d: torch.Tensor,
    t_min: torch.Tensor,
    t_max: torch.Tensor,
    occ_bitfield: torch.Tensor,
    aabb: torch.Tensor,
    step_size: float,
    max_steps: int,
):
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
