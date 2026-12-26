import torch

def fem_hexahedral_stiffness(
    u_elem: torch.Tensor,
    B_1d: torch.Tensor,
    D_1d: torch.Tensor,
    q_data: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
