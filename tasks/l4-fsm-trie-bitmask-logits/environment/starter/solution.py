import torch

def fsm_bitmask_top_p_probs(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    top_p: float,
    temperature: float,
) -> torch.Tensor:
    raise NotImplementedError("Build your Ascend C extension (bash build.sh) and wire it here.")
