import torch

def equivariant_cg_tp(
    x: torch.Tensor,
    sh: torch.Tensor,
    w: torch.Tensor,
    src_idx: torch.Tensor,
    row_ptr: torch.Tensor,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
