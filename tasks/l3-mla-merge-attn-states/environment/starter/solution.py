import torch

def mla_merge_attn_states(
    split_out: torch.Tensor,
    split_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
